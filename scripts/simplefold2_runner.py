"""SimpleFold2 inference adapter shared by regular predictions and fast screening."""

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Lock
from zipfile import BadZipFile

if __package__:
    from . import config
    from .gpu_schedule import gpu_run
    from .prediction_io import file_identity, publish_prediction, write_token_prediction
    from .utils import chain_label, file_sha256
    from .workflow import positive_int
else:
    import config
    from gpu_schedule import gpu_run
    from prediction_io import file_identity, publish_prediction, write_token_prediction
    from utils import chain_label, file_sha256
    from workflow import positive_int


BACKEND = Path(__file__).with_name("simplefold2_backend.py")


def add_predictor_arguments(parser):
    parser.add_argument("--sf-model", default=config.MODELS[config.SIMPLEFOLD2].checkpoint, help="Apple checkpoint name or absolute model directory")
    parser.add_argument("--simplefold2-python", default=os.environ.get("SIMPLEFOLD2_PYTHON", sys.executable),
                        help="Python from the environment where Apple SimpleFold2 is installed")
    parser.add_argument("--sampler", choices=("reference", "cuda-graph"), default="cuda-graph")
    parser.add_argument("--sf-workers", "--screen-workers", dest="screen_workers", type=positive_int, help="Maximum concurrent SimpleFold2 replicas")
    parser.add_argument("--offload-plm", action="store_true", help="Trade throughput for lower peak GPU memory")
    parser.add_argument("--cache-dir", type=Path, help="Apple SimpleFold2 weights cache")


def predictor_python(args):
    if args.devices is not None and args.device not in ("cuda", "cuda:0"):
        raise ValueError("--devices runs each SimpleFold2 replica on its local cuda:0")
    if args.sampler == "cuda-graph" and not re.fullmatch(r"cuda(?::[0-9]+)?", args.device):
        raise ValueError("--sampler cuda-graph requires --device cuda or cuda:N")
    interpreter = shutil.which(os.path.expanduser(args.simplefold2_python))
    if not interpreter:
        raise ValueError(f"Cannot execute SimpleFold2 Python: {args.simplefold2_python}")
    return interpreter


def predictor_settings(args, interpreter, *, include_weights=True):
    checkpoint = Path(args.sf_model).expanduser()
    cache = args.cache_dir or Path(os.environ.get("SIMPLEFOLD2_CACHE") or "~/.cache/simplefold2")
    settings = dict(model=args.sf_model, sampler=args.sampler,
                    cache=str(cache.expanduser().resolve()), device_type=args.device.split(":")[0],
                    interpreter=file_identity(Path(interpreter)),
                    backend=file_sha256(BACKEND))
    if checkpoint.is_dir():
        suffixes = (".yaml", ".json", ".safetensors") if include_weights else (".yaml", ".json")
        settings["checkpoint"] = [file_identity(p) for p in sorted(checkpoint.iterdir())
                                  if p.suffix in suffixes]
    return settings


def protein_chain(chain_id, sequence, alignment):
    chain = {"molecule_type": "protein", "chain_ids": [chain_id], "sequence": sequence}
    if alignment is not None:
        chain["main_msa_file_paths"] = str(alignment.resolve())
    return chain


def read_score(output, name, seed):
    prefix = output / name / f"seed_{seed}" / f"{name}_seed_{seed}"
    structure = prefix.with_name(f"{prefix.name}_sample_0.cif")
    if not structure.is_file() or not structure.stat().st_size:
        raise ValueError("Missing structure")
    confidence = prefix.with_name(f"{prefix.name}_confidences.json")
    if not confidence.is_file():
        raise ValueError("Missing confidence score")
    summary = json.loads(confidence.read_text(encoding="utf-8"))
    score = summary.get("iptm") if isinstance(summary, dict) else None
    if not isinstance(score, (float, int)) or isinstance(score, bool) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Missing or invalid ipTM")
    return structure, score


def offload_replica_limit(checkpoints):
    """Estimate a host-memory budget for the structure, confidence and two PLMs."""
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
    # The job can have a smaller cgroup-v2 allocation than the host.
    for record in Path("/proc/self/cgroup").read_text().splitlines():
        if record.startswith("0::"):
            mount = Path("/sys/fs/cgroup")
            group = mount / record[3:].lstrip("/")
            while group.is_relative_to(mount):
                limit = group / "memory.max"
                usage = group / "memory.current"
                if limit.is_file() and usage.is_file():
                    value = limit.read_text().strip()
                    if value != "max":
                        available = min(available, int(value) - int(usage.read_text()))
                group = group.parent
    checkpoint_bytes = sum(p.stat().st_size for folder in checkpoints for p in Path(folder).glob("*.safetensors"))
    # ESM-C 6B and E1 600M at two bytes per parameter, plus 25% for runtime buffers.
    budget = math.ceil(1.25 * (checkpoint_bytes + 6_600_000_000 * 2))
    return max(1, available // budget)


def forwarded_options(args):
    options = ["--simplefold2-python", args.simplefold2_python, "--sf-model", args.sf_model,
               "--sampler", args.sampler, "--device", args.device]
    if args.offload_plm:
        options.append("--offload-plm")
    if args.cache_dir:
        options.extend(["--cache-dir", str(args.cache_dir.expanduser().resolve())])
    if args.screen_workers:
        options.extend(["--sf-workers", str(args.screen_workers)])
    return options


def prepare_checkpoints(interpreter, args, output):
    manifest = output / "checkpoints.json"
    command = [interpreter, str(BACKEND), "prepare", args.sf_model,
               str(args.cache_dir.expanduser().resolve()) if args.cache_dir else "", str(manifest)]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if result.returncode:
        raise RuntimeError(f"SimpleFold2 checkpoint preparation failed: {result.stdout[-1500:]}")
    return json.loads(manifest.read_text(encoding="utf-8"))


def predict(output, records, interpreter, args, checkpoints, devices, cancelled, *, seeds, msa_mode, write_pae, log):
    inputs = output / "queries.json"
    queries = {}
    for name, (sequences, paths) in records.items():
        # Identical crops can have different alignments. Keep one path per chain.
        chains = [protein_chain(chain_label(i), seq, path)
                  for i, (seq, path) in enumerate(zip(sequences, paths or [None] * len(sequences), strict=True))]
        queries[name] = {"chains": chains}
    inputs.write_text(json.dumps({"queries": queries}, indent=2) + "\n", encoding="utf-8")
    command = [interpreter, str(BACKEND), args.sampler, "predict", "--input", str(inputs),
               "--out", str(output), "--model", checkpoints[0], "--backend", "torch",
               "--device", args.device, "--msa-mode", msa_mode,
               "--seeds", ",".join(map(str, seeds)), "--confidence", "--quiet"]
    if write_pae:
        command.append("--write-pae")
    if checkpoints[1]:
        command.extend(["--confidence-model", checkpoints[1]])
    if args.offload_plm:
        command.append("--offload-plm")
    if args.cache_dir:
        command.extend(["--cache-dir", str(args.cache_dir.expanduser().resolve())])
    print(json.dumps(command), file=log, flush=True)
    result = gpu_run(command, devices, cancelled, stdout=log, stderr=subprocess.STDOUT if log else None)
    if result.returncode in (-2, 130):
        raise KeyboardInterrupt
    return result.returncode


def normalize_output(output, name, seed, destination):
    """Translate Apple's dense confidence output to the shared structure and confidence files."""
    import numpy as np
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    structure, _ = read_score(output, name, seed)
    prefix = f"{name}_seed_{seed}"
    summary = json.loads(structure.with_name(prefix + "_confidences.json").read_text())
    if "avg_plddt" in summary:
        summary["mean_plddt"] = summary["avg_plddt"]
    atoms = MMCIF2Dict(str(structure))
    plddt = [float(score) for atom, score in zip(atoms["_atom_site.label_atom_id"],
                                               atoms["_atom_site.B_iso_or_equiv"], strict=True) if atom == "CA"]
    with np.load(structure.with_name(prefix + "_pae.npz"), allow_pickle=False) as archive:
        chain_ids = archive["token_chain_ids"].astype(str).tolist()
        residue_ids = archive["token_res_ids"].tolist()
        pae = archive["pae"]
    # Match the chain order used by the other backends, even for more than two chains.
    matrix = summary.get("chain_pair_iptm")
    if isinstance(matrix, dict):
        labels = list(dict.fromkeys(chain_ids))
        summary["chain_pair_iptm"] = [[matrix.get(a, {}).get(b) for b in labels] for a in labels]
    write_token_prediction(destination, structure, summary, pae, plddt, chain_ids, residue_ids)


class SimpleFold2Runner:
    """One checkpoint preparation and replica budget per workflow, shared by all GPU lanes."""

    def __init__(self, args):
        self.args = args
        self.interpreter = predictor_python(args)
        # Standard predictions track weight changes separately from parameter conflicts.
        self.settings = predictor_settings(args, self.interpreter, include_weights=False)
        self.settings["offload_plm"] = args.offload_plm
        self.limit = len(args.devices.split(",")) if args.devices else 1
        if args.screen_workers:
            self.limit = min(self.limit, args.screen_workers)
        self.lock = Lock()
        self.slots = None

    def __str__(self):
        return f"{self.interpreter} {BACKEND} {self.args.sampler}"

    def metadata(self):
        return dict(checkpoint=self.settings["model"], binary=self.interpreter, backend=self.settings,
                    binary_mtime_ns=BACKEND.stat().st_mtime_ns, weights_dir=self.settings["cache"])

    def limits(self, capabilities, batch_size, seed_limit):
        return batch_size, seed_limit

    def prepare(self, work):
        with self.lock:
            if self.slots is None:
                self.checkpoints = [self.args.sf_model, None]
                if self.limit > 1:
                    self.checkpoints = prepare_checkpoints(self.interpreter, self.args, work)
                    if self.args.offload_plm:
                        self.limit = min(self.limit, offload_replica_limit(self.checkpoints))
                self.slots = BoundedSemaphore(self.limit)

    def run(self, groups, devices, cancelled, log, resume):
        """A group is one complex, with the same ordered seed list across the batch."""
        seeds = [fold.seed for fold in groups[0]]
        records = {}
        for i, group in enumerate(groups, 1):
            first = group[0]
            name = first.target.parent.parent.name
            if not re.fullmatch(r"pair_[0-9]+", name) or name in records:
                name = f"query_{i:09d}"
            records[name] = (first.sequences, first.alignments)
        mode = "provided" if groups[0][0].alignments else "single"
        method = "native_batch" if len(groups) * len(seeds) > 1 else "individual"
        pending = {fold.target: fold for group in groups for fold in group}
        try:
            with TemporaryDirectory(prefix=config.PREDICTION_WORK_PREFIX, dir=groups[0][0].target.parent) as temp:
                work = Path(temp)
                self.prepare(work)
                with self.slots:
                    if cancelled.is_set():
                        raise KeyboardInterrupt
                    code = predict(work, records, self.interpreter, self.args, self.checkpoints, devices, cancelled,
                                   seeds=seeds, msa_mode=mode, write_pae=True, log=log)
                for name, group in zip(records, groups, strict=True):
                    for fold in group:
                        if cancelled.is_set():
                            raise KeyboardInterrupt
                        error = None
                        try:
                            with TemporaryDirectory(prefix=config.PREDICTION_WORK_PREFIX, dir=fold.target.parent) as stage:
                                result = Path(stage) / "result"
                                normalize_output(work, name, fold.seed, result)
                                publish_prediction(result, fold.target, fold.metadata, fold.sequences)
                                if method == "individual":
                                    print(f"Saved {fold.target}", file=log, flush=True)
                        except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError, BadZipFile,
                                EOFError, StopIteration, OverflowError) as exc:
                            reason = f"predictor exit code {code}, {exc}" if code else str(exc)
                            error = RuntimeError(f"SimpleFold2 {name} seed {fold.seed}: {reason}")
                        del pending[fold.target]
                        yield fold, method, error
        except (OSError, ValueError, RuntimeError) as exc:
            for fold in pending.values():
                yield fold, method, exc
