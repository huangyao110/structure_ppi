"""SimpleFold2 inference adapter shared by regular predictions and fast screening."""

import json
import math
import os
import re
import shlex
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Event, Lock, Thread
from zipfile import BadZipFile

if __package__:
    from . import config, environment, sf2_native
    from .gpu_profile import active_sample
    from .gpu_schedule import gpu_run
    from .prediction_io import file_identity, publish_prediction, read_atom_site, write_token_prediction
    from .utils import chain_label, file_sha256
else:
    import config
    import environment
    import sf2_native
    from gpu_profile import active_sample
    from gpu_schedule import gpu_run
    from prediction_io import file_identity, publish_prediction, read_atom_site, write_token_prediction
    from utils import chain_label, file_sha256


BACKEND = Path(__file__).with_name("simplefold2_backend.py")
WORKER = BACKEND.with_name("sf2_worker.py")
PLM_SOURCES = {"SIMPLEFOLD2_ESMC": "--esmc", "SIMPLEFOLD2_E1": "--e1"}
# Only allow forward migrations between these checked implementations. A new
# source hash must pass the output comparisons before it can be listed here.
VERIFIED_CUDA_SOURCES = (
    "787537abd6794e325e075c70f47b7485b76dc2b29b83dade0a8883b5dc7ae90a",
    "e820cbc6ff85d51981478dee861a1aee5d925bfee993aced2076d6c3b534f43b",
    "c8257aeaef1e261252393e4dabe92864b9a42fa09af818c2f6ffd424f7976345",
)
# The resident transfer change also affects the Python sources. Only migrate
# this exact pair of revisions. Explicit step counts additionally fingerprint
# the worker, even when using the default number of steps.
RESIDENT_CUDA_SOURCE = "e67da1fd9982187153d02067fd0d2ced5ef5ae0628da0441af33e465acb5b9e8"
RESIDENT_SOURCE_UPGRADE = {
    "backend": ("320c32d21d57a66b337d4e95068b7388438ad744eaf3e912fcff214982174a51",
                "6adb85396a7d219dbe1234119bec1b6331d236515a0b3da18c7ee19ac9303613"),
    "batch_source": ("7006bc73a81caae6543112fed0d40597e53780ef22c8329fe305149e18830476",
                     "8711761e37d110c6489244993f0bff027af63b66066c62155d84952a4e7f19b9"),
    "worker": ("51bef81a5e8244de29096f4d418c9c75fca17b16ac7b570f2cefb7819511b269",
               "ca3932ca0b4857a60277085d70e433fedf2416e582bda9af5e74db0e9901293f"),
}


# Only the resident queue changed. Keep all checkpoint, kernel, interpreter,
# seed and sampling fields in the comparison, including any explicit step count.
SINGLE_QUERY_SOURCE = "c420bb165565af3ae2167ff749bca48e5662bd83376de1617c4c47c13cc59474"


def compatible_settings(old, new):
    if old == new:
        return True
    if (new.get("batch_source") == SINGLE_QUERY_SOURCE and new.get("sampler") == "native"
            and new.get("cuda_source") == RESIDENT_CUDA_SOURCE
            and new.get("backend") == RESIDENT_SOURCE_UPGRADE["backend"][1]):
        new = dict(new, batch_source=RESIDENT_SOURCE_UPGRADE["batch_source"][1])
        if old == new:
            return True
    source = old.get("cuda_source")
    if old.get("sampler") != "native" or source not in VERIFIED_CUDA_SOURCES:
        return False
    if new.get("cuda_source") == RESIDENT_CUDA_SOURCE:
        migrated = dict(old, cuda_source=RESIDENT_CUDA_SOURCE)
        for key, (before, after) in RESIDENT_SOURCE_UPGRADE.items():
            if key == "worker" and "steps" not in old and key not in old:
                continue
            if old.get(key) != before:
                return False
            migrated[key] = after
        return migrated == new
    if new.get("cuda_source") not in VERIFIED_CUDA_SOURCES[VERIFIED_CUDA_SOURCES.index(source) + 1:]:
        return False
    return dict(old, cuda_source=new["cuda_source"]) == new


def compatible_prediction(previous, requested):
    old, new = previous.get("backend"), requested.get("backend")
    if not isinstance(old, dict) or not isinstance(new, dict) or not compatible_settings(old, new):
        return False
    candidate = dict(previous, backend=new)
    # Reinstalling the same Python script changes mtime but retains its SHA-256.
    if new.get("backend") and "binary_mtime_ns" in requested and "binary_mtime_ns" in previous:
        candidate["binary_mtime_ns"] = requested["binary_mtime_ns"]
    return candidate == requested


def plm_sources():
    return {name: str(Path(value).expanduser().resolve())
            for name in PLM_SOURCES if (value := os.getenv(name))}


def predictor_python(args):
    if args.devices is not None and args.device not in ("cuda", "cuda:0"):
        raise ValueError("--devices runs each SimpleFold2 replica on its local cuda:0")
    if args.sampler != "reference" and not re.fullmatch(r"cuda(?::[0-9]+)?", args.device):
        raise ValueError("SimpleFold2 requires --device cuda or cuda:N")
    args.cache_dir = config.sf2_cache(args)
    interpreter = environment.simplefold2_python(args, {}, prepare=True)
    if not interpreter:
        raise ValueError(f"Cannot execute SimpleFold2 Python: {args.simplefold2_python}")
    if args.sampler in ("native", "auto"):
        args.offload_plm = True
        try:
            args.sf_library = sf2_native.build(environment.environment_dir(), sf2_native.compiler())
            args.sampler = "native"
        except (OSError, RuntimeError) as exc:
            if args.sampler == "native":
                raise
            print(f"SimpleFold2: {exc}. Using CUDA Graphs.", file=sys.stderr, flush=True)
            args.sampler = "cuda-graph"
    return str(interpreter)


def predictor_settings(args, interpreter, *, include_weights=True):
    checkpoint = Path(args.sf_model).expanduser()
    cache = config.sf2_cache(args)
    settings = dict(model=args.sf_model, sampler=args.sampler,
                    cache=str(cache.expanduser().resolve()), device_type=args.device.split(":")[0],
                    interpreter=file_identity(Path(interpreter)),
                    backend=file_sha256(BACKEND))
    if args.sampler == "native":
        settings["cuda_source"] = sf2_native.fingerprint()
        settings["batch_source"] = file_sha256(BACKEND.with_name("sf2_batch.py"))
    if getattr(args, "sf_steps", None) is not None:
        settings.update(steps=args.sf_steps, worker=file_sha256(WORKER))
    if not args.simplefold2_python:
        settings["runtime"] = config.SF2_REVISION
    settings.update(plm_sources())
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
    if __package__:
        from .sf2_batch import available_host_bytes
    else:
        from sf2_batch import available_host_bytes

    available = available_host_bytes()
    checkpoint_bytes = sum(p.stat().st_size for folder in checkpoints for p in Path(folder).glob("*.safetensors"))
    # ESM-C 6B and E1 600M at two bytes per parameter, plus 25% for runtime buffers.
    budget = math.ceil(1.25 * (checkpoint_bytes + 6_600_000_000 * 2))
    return max(1, available // budget)


def _worker(interpreter, args, *, session=False):
    # Ignore inherited Python search paths in managed environments. Keep the
    # script directory importable so the sibling native bridge can be loaded.
    flags = [] if args.simplefold2_python else ["-EsB"]
    if session:
        steps = ["--sf-steps", str(args.sf_steps)] if args.sf_steps is not None else []
        return [interpreter, *flags, str(WORKER), *steps]
    return [interpreter, *flags, str(BACKEND)]


def prepare_checkpoints(interpreter, args, output):
    manifest = output / "checkpoints.json"
    command = [*_worker(interpreter, args), "prepare", args.sf_model,
               str(config.sf2_cache(args)), str(manifest)]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                            env={**os.environ, **config.hub_environment(config.sf2_cache(args))})
    if result.returncode:
        raise RuntimeError(f"SimpleFold2 checkpoint preparation failed: {result.stdout[-1500:]}")
    return json.loads(manifest.read_text(encoding="utf-8"))


def write_queries(output, records):
    inputs = output / "queries.json"
    queries = {}
    for name, (sequences, paths) in records.items():
        # Identical crops can have different alignments. Keep one path per chain.
        chains = [protein_chain(chain_label(i), seq, path)
                  for i, (seq, path) in enumerate(zip(sequences, paths or [None] * len(sequences), strict=True))]
        queries[name] = {"chains": chains}
    inputs.write_text(json.dumps({"queries": queries}, indent=2) + "\n", encoding="utf-8")
    return inputs


def prediction_command(interpreter, args, inputs, checkpoints, seeds, msa_mode, write_pae, *, resident=False):
    model, confidence = checkpoints
    library = [str(args.sf_library)] if args.sampler == "native" else []
    command = [
        *_worker(interpreter, args, session=resident or bool(getattr(args, "sf_steps", None))),
        args.sampler, *library, "predict",
        "--input", str(inputs), "--out", str(inputs.parent),
        "--model", model, "--backend", "torch", "--device", args.device,
        "--msa-mode", msa_mode, "--seeds", ",".join(map(str, seeds)),
        "--confidence", "--quiet",
    ]
    if write_pae:
        command.append("--write-pae")
    if confidence:
        command.extend(["--confidence-model", confidence])
    if args.offload_plm:
        command.append("--offload-plm")
    for name, path in plm_sources().items():
        command.extend([PLM_SOURCES[name], path])
    command.extend(["--cache-dir", str(config.sf2_cache(args))])
    return command


def log_timings(output, args, log):
    """Keep the per-query timings after a temporary worker directory is removed."""
    metadata = output / "run_metadata.json"
    if not metadata.is_file():
        return
    try:
        report = json.loads(metadata.read_text(encoding="utf-8"))
        for name, query in report["queries"].items():
            if "timings" in query:
                row = dict(query=name, checkpoint=args.sf_model, sampler=args.sampler, timings=query["timings"])
                if getattr(args, "sf_steps", None) is not None:
                    row["steps"] = args.sf_steps
                print(json.dumps(row), file=log, flush=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"SimpleFold2 timing metadata unavailable: {exc}", file=log, flush=True)


@contextmanager
def watch_queries(folder, records, on_query):
    """SimpleFold2 updates its metadata after finishing all seeds for each query."""
    if on_query is None or len(records) < 2:
        yield
        return
    stop = Event()

    def watch():
        metadata = folder / "run_metadata.json"
        last = None
        seen = set()
        while not stop.wait(0.5):
            try:
                stamp = metadata.stat().st_mtime_ns
                if last == stamp:
                    continue
                queries = json.loads(metadata.read_text(encoding="utf-8"))["queries"]
            except (OSError, KeyError, TypeError, ValueError):
                # The worker rewrites this file in place. Retry incomplete reads.
                continue
            last = stamp
            if isinstance(queries, dict):
                for name in queries.keys() - seen:
                    if name in records:
                        on_query(name)
                        seen.add(name)

    thread = Thread(target=watch, name="simplefold2-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


class BatchWorker:
    """One private command channel per device lane. Logs never carry control messages."""

    model = config.SIMPLEFOLD2

    def __init__(self, cache=None):
        self.cache = cache
        self.child = self.channel = None

    def close(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.child is None:
            return
        child, self.child = self.child, None
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    def request(self, command, devices, cancelled, log, inputs, seeds, msa_mode):
        try:
            if cancelled.is_set():
                raise KeyboardInterrupt
            if self.child is not None and self.child.poll() is not None:
                self.close()
            if self.child is None:
                env = os.environ.copy()
                if self.cache is not None:
                    env.update(config.hub_environment(self.cache))
                if devices:
                    env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
                self.channel, remote = socket.socketpair()
                with remote:
                    env["_STRUCTPPI_SF2_FD"] = str(remote.fileno())
                    self.child = subprocess.Popen(command, env=env, pass_fds=(remote.fileno(),), stdout=log,
                                                  stderr=subprocess.STDOUT,
                                                  start_new_session="STRUCTPPI_GPU_PROCESS_GROUP" not in env)
                self.channel.settimeout(0.2)
                print(f"Started resident simplefold2 pid={self.child.pid}", file=log, flush=True)
            else:
                print(f"Reusing SimpleFold2 worker {self.child.pid} for {inputs}", file=log, flush=True)
                request = [str(inputs), str(inputs.parent), seeds, msa_mode]
                self.channel.sendall((json.dumps(request) + "\n").encode())
            while not cancelled.is_set():
                try:
                    reply = self.channel.recv(1)
                except TimeoutError:
                    sample = active_sample.get()
                    if sample:
                        sample.poll(self.child.pid)
                    continue
                if reply in (b"0", b"1"):
                    return int(reply)
                raise RuntimeError(f"SimpleFold2 worker exited before completing {inputs.parent.name}")
            raise KeyboardInterrupt
        except BaseException:
            if self.child is not None and self.child.poll() is None:
                self.child.terminate()
            self.close()
            raise


def predict(output, records, interpreter, args, checkpoints, devices, cancelled, *, seeds, msa_mode, write_pae, log,
            on_query=None, worker=None):
    inputs = write_queries(output, records)
    command = prediction_command(interpreter, args, inputs, checkpoints, seeds, msa_mode, write_pae,
                                 resident=worker is not None)
    if worker is None or worker.child is None:
        print(shlex.join(command), file=log, flush=True)
    with watch_queries(output, records, on_query):
        if worker is None:
            code = gpu_run(command, devices, cancelled, stdout=log, stderr=subprocess.STDOUT if log else None,
                           env={**os.environ, **config.hub_environment(config.sf2_cache(args))}).returncode
        else:
            code = worker.request(command, devices, cancelled, log, inputs, seeds, msa_mode)
    if code in (-2, 130):
        raise KeyboardInterrupt
    log_timings(output, args, log)
    return code


def normalize_output(output, name, seed, destination):
    """Translate Apple's dense confidence output to the shared structure and confidence files."""
    import numpy as np

    structure, _ = read_score(output, name, seed)
    prefix = f"{name}_seed_{seed}"
    summary = json.loads(structure.with_name(prefix + "_confidences.json").read_text())
    if "avg_plddt" in summary:
        summary["mean_plddt"] = summary["avg_plddt"]
    atoms = read_atom_site(structure)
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
    return atoms


class SimpleFold2Runner:
    """One checkpoint preparation and replica budget per workflow, shared by all GPU lanes."""

    model = config.SIMPLEFOLD2

    def resident_worker(self, devices):
        if self.args.simplefold2_python or (devices and len(devices) > 1):
            return None
        return BatchWorker(config.sf2_cache(self.args))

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
        info = dict(checkpoint=self.settings["model"], binary=self.interpreter, backend=self.settings,
                    binary_mtime_ns=BACKEND.stat().st_mtime_ns, weights_dir=self.settings["cache"])
        if "steps" in self.settings:
            info["parameters"] = {"steps": self.settings["steps"]}
        return info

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

    def run(self, groups, devices, cancelled, log, resume, *, worker=None):
        """A group is one complex, with the same ordered seed list across the batch."""
        seeds = [fold.seed for fold in groups[0]]
        records = {}
        for i, group in enumerate(groups, 1):
            first = group[0]
            name = first.target.parent.parent.name
            if not re.fullmatch(r"pair_[0-9]+", name) or name in records:
                name = f"query_{i:09d}"
            records[name] = (first.sequences, first.alignments)
        by_query = dict(zip(records, groups, strict=True))

        def report_query(name):
            for fold in by_query[name]:
                fold.on_result()

        on_query = report_query if getattr(groups[0][0], "on_result", None) else None
        mode = "provided" if groups[0][0].alignments else "single"
        method = "native_batch" if len(groups) * len(seeds) > 1 else "individual"
        pending = {fold.target: fold for group in groups for fold in group}
        try:
            with TemporaryDirectory(prefix=config.PREDICTION_WORK_PREFIX, dir=groups[0][0].target.parent) as temp:
                work = Path(temp)
                self.prepare(work)
                if self.limit < len(getattr(self.args, "device_groups", (None,))):
                    # Limited replicas must release host memory before another lane can run.
                    worker = None
                if worker is not None:
                    method = "resident"
                with self.slots:
                    if cancelled.is_set():
                        raise KeyboardInterrupt
                    code = predict(work, records, self.interpreter, self.args, self.checkpoints, devices, cancelled,
                                   seeds=seeds, msa_mode=mode, write_pae=True, log=log, on_query=on_query, worker=worker)
                for name, group in by_query.items():
                    for fold in group:
                        if cancelled.is_set():
                            raise KeyboardInterrupt
                        error = None
                        try:
                            with TemporaryDirectory(prefix=config.PREDICTION_WORK_PREFIX, dir=fold.target.parent) as stage:
                                result = Path(stage) / "result"
                                atoms = normalize_output(work, name, fold.seed, result)
                                publish_prediction(result, fold.target, fold.metadata, fold.sequences, table=atoms)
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
