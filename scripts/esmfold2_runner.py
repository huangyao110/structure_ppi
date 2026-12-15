"""Route Python ESMFold2 through the regular job, GPU, publication and scoring paths."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

if __package__:
    from . import config
    from .gpu_schedule import gpu_run
    from .prediction_io import file_identity, publish_prediction, structure_positions, write_token_prediction
    from .utils import file_sha256
    from .workflow import nonnegative_float, positive_int, seed_value
else:
    import config
    from gpu_schedule import gpu_run
    from prediction_io import file_identity, publish_prediction, structure_positions, write_token_prediction
    from utils import file_sha256
    from workflow import nonnegative_float, positive_int, seed_value


WORKER = Path(__file__).with_name("esmfold2_backend.py")


def add_arguments(parser):
    group = parser.add_argument_group("ESMFold2")
    group.add_argument("--backend", choices=("cuda", "python"),
                       help="Select the ESMFold2 backend only. Other models keep their own backend.")
    group.add_argument("--esm-python", help="Interpreter with the optional esm package")
    group.add_argument("--esm-model", default=os.environ.get("ESMFOLD2_MODEL", config.ESMFOLD2_PYTHON_MODEL),
                       help="Python checkpoint directory or model ID")
    group.add_argument("--esmc", default=os.environ.get("ESMC_MODEL"), help="ESMC checkpoint or model ID")
    group.add_argument("--ccd", help="Directory containing ccd.pkl")
    group.add_argument("--esm-cache-dir", type=Path, help="Reuse embeddings in this trusted local cache across runs")
    group.add_argument("--embed-seed", type=seed_value, default=0, help="Seed for reusable input features")
    group.add_argument("--esmc-precision", choices=("bf16", "fp32", "fp8"), default=config.ESMFOLD2_PRECISION)
    group.add_argument("--max-msa-sequences", type=positive_int, default=config.ESMFOLD2_MAX_MSA_SEQUENCES)
    group.add_argument("--num-loops", type=positive_int, default=config.ESMFOLD2_LOOPS)
    group.add_argument("--num-sampling-steps", type=positive_int, default=config.ESMFOLD2_SAMPLING_STEPS)
    group.add_argument("--lm-dropout", type=nonnegative_float, default=config.ESMFOLD2_LM_DROPOUT)
    group.add_argument("--chunk-size", type=positive_int)


def forwarded_options(args):
    if args.backend != "python":
        return ["--backend", "cuda"] if os.getenv("STRUCTPPI_ESM_BACKEND") else []
    options = ["--backend", "python"]
    for key in ("esm_python", "esm_model", "esmc", "ccd", "esm_cache_dir", "embed_seed", "esmc_precision",
                "max_msa_sequences", "num_loops", "num_sampling_steps", "lm_dropout", "chunk_size", "device"):
        value = getattr(args, key, None)
        if value is not None:
            options.extend(["--" + key.replace("_", "-"), str(value)])
    return options


def model_path(value):
    if value and Path(value).expanduser().is_dir():
        return str(Path(value).expanduser().resolve())
    return value


def normalize_output(work, name, result, sequences):
    import numpy as np

    folder = work / name
    cif = folder / config.BOLTZ_STRUCTURE_PATTERN.format(name=name)
    positions, _ = structure_positions(cif, sequences)
    with np.load(folder / config.BOLTZ_PAE_PATTERN.format(name=name), allow_pickle=False) as data:
        pae = data["pae"]
    with np.load(folder / config.BOLTZ_PLDDT_PATTERN.format(name=name), allow_pickle=False) as data:
        plddt = data["plddt"].astype(float) * 100
    summary = json.loads((folder / config.BOLTZ_CONFIDENCE_PATTERN.format(name=name)).read_text())
    summary["mean_plddt"] = float(plddt.mean())
    matrix = summary.pop("pair_chains_iptm", None)
    if matrix is not None:
        summary["chain_pair_iptm"] = [[matrix[str(i)][str(j)] for j in range(len(sequences))]
                                      for i in range(len(sequences))]
    chains, residues = zip(*positions)
    write_token_prediction(result, cif, summary, pae, plddt.tolist(), chains, residues)


class PythonEsmRunner:
    def __init__(self, args):
        python = args.esm_python or os.environ.get("ESMFOLD2_PYTHON") or sys.executable
        self.python = shutil.which(os.path.expanduser(python))
        if not self.python:
            raise ValueError(f"Cannot execute ESMFold2 Python: {python}")
        self.device = args.device
        self.cache = str(args.esm_cache_dir.expanduser().resolve()) if args.esm_cache_dir else None
        self.parameters = dict(loops=args.num_loops, steps=args.num_sampling_steps,
                               chunk_size=args.chunk_size, lm_dropout=args.lm_dropout)
        self.settings = dict(name="esm-python", model=model_path(args.esm_model), esmc=model_path(args.esmc),
                             ccd=model_path(args.ccd), precision=args.esmc_precision, max_msa=args.max_msa_sequences,
                             seed=args.embed_seed, device_type=args.device.split(":")[0],
                             interpreter=file_identity(Path(self.python)),
                             code={p.name: file_sha256(p) for p in WORKER.parent.glob("esmfold2_*.py")})

    def __str__(self):
        return f"{self.python} {WORKER}"

    def metadata(self):
        return dict(checkpoint=self.settings["model"], binary=self.python, backend=self.settings, output_format="cif",
                    binary_mtime_ns=WORKER.stat().st_mtime_ns, weights_dir=self.settings["model"],
                    parameters=self.parameters)

    def limits(self, capabilities, batch_size, seed_limit):
        return batch_size, seed_limit

    def run(self, groups, devices, cancelled, log, resume):
        method = "native_batch" if sum(map(len, groups)) > 1 else "individual"
        queries, pending = [], {}
        for index, group in enumerate(groups):
            name = f"query_{index}"
            first = group[0]
            queries.append(dict(name=name, sequences=first.sequences, seeds=[f.seed for f in group],
                                alignments=[str(p.resolve()) for p in first.alignments],
                                digests=first.metadata["alignments"]))
            for fold in group:
                pending[f"{name}_{fold.seed}"] = fold
        try:
            with TemporaryDirectory(prefix=config.PREDICTION_WORK_PREFIX, dir=first.target.parent) as temp:
                work = Path(temp)
                manifest = work / "request.json"
                embedding = dict(self.settings, weights=first.metadata["weights"])
                manifest.write_text(json.dumps(dict(embedding=embedding, device=self.device, cache=self.cache,
                                                    queries=queries, **self.parameters)))
                code = gpu_run([self.python, "-B", str(WORKER), str(manifest)], devices, cancelled, stdout=log,
                               stderr=subprocess.STDOUT if log else None).returncode
                if code in (-2, 130):
                    raise KeyboardInterrupt
                for name in list(pending):
                    if cancelled.is_set():
                        raise KeyboardInterrupt
                    fold = pending.pop(name)
                    error = None
                    try:
                        with TemporaryDirectory(prefix=config.PREDICTION_WORK_PREFIX, dir=fold.target.parent) as stage:
                            result = Path(stage) / "result"
                            normalize_output(work, name, result, fold.sequences)
                            publish_prediction(result, fold.target, fold.metadata, fold.sequences)
                    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, BadZipFile, EOFError) as exc:
                        error = RuntimeError(f"ESMFold2 Python {name} (exit {code}): {exc}")
                    yield fold, method, error
        except (OSError, RuntimeError, ValueError) as exc:
            for fold in pending.values():
                yield fold, method, exc
