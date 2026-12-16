"""One LocalFold ESMFold2 server per GPU lane, for the lifetime of a workflow."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import config
    from .gpu_profile import active_sample
else:
    import config
    from gpu_profile import active_sample


FP8_ERROR = "sharded triangle: the FP8 GEMM takes the outgoing (TN) form only"
FP8_FALLBACK = {"no_fp8": True, "reason": "sharded_triangle"}


class Ef2Worker:
    """Drive the native --serve directory protocol. Only one job runs at a time."""

    @classmethod
    def create(cls, binary, weights, devices):
        if devices and len(devices) > 1:
            return None  # cf-ef2 cannot combine --gpus with --serve.
        tools = binary.parent / "cpp" / "featurise"
        fetch, features = tools / "fetch-weights", tools / "ef2-featurise"
        if not (os.access(fetch, os.X_OK) and os.access(features, os.X_OK)):
            # The localfold wheel ships both tools as one executable, selected by argv[0].
            fetch, features = binary.with_name("cf-fetch"), None
            if not os.access(fetch, os.X_OK):
                return None
        return cls(binary, weights, devices, fetch, features)

    def __init__(self, binary, weights, devices, fetch, features):
        self.binary = binary
        self.weights = weights
        self.devices = devices
        self.fetch = fetch
        self.temp = TemporaryDirectory(prefix="structppi-ef2-")
        self.root = Path(self.temp.name).resolve()
        self.features = features or self.root / "ef2-featurise"
        if features is None:
            self.features.symlink_to(fetch)
        self.bundles = None
        self.child = None
        self.no_fp8 = False
        self.fp8_limit = None

    def load_bundles(self, log):
        if self.bundles is not None:
            return
        result = subprocess.run([self.fetch, f"--weights-dir={self.weights}", "ef2"],
                                stdout=subprocess.PIPE, stderr=log, text=True, errors="replace")
        paths = [line.removeprefix("ef2: ") for line in result.stdout.splitlines() if line.startswith("ef2: /")]
        if result.returncode or len(paths) != 2 or not all(Path(p).is_dir() for p in paths):
            raise RuntimeError(f"Cannot resolve ESMFold2 bundles under {self.weights}: {result.stdout[-500:]}")
        self.bundles = paths

    def prepare(self, directory, flags, log):
        """Featurisation is CPU-only and can overlap the previous GPU request."""
        command = [self.features, "input", f"--fold-bundle={self.bundles[0]}", *flags]
        ccd = self.weights / "ccd" / "components.cif"
        if ccd.is_file():
            command.append(f"--ccd={ccd}")
        result = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT if log else None)
        if result.returncode:
            raise RuntimeError(f"ef2-featurise exit code {result.returncode}")
        return directory / "input"

    def _send(self, lines):
        if any("\n" in s or "\r" in s for s in lines):
            raise ValueError("Invalid newline in cf-ef2 job path or argument")
        staged = self.root / "fold.tmp"
        staged.write_text("\n".join(lines) + "\n", encoding="utf-8")
        staged.replace(self.root / "fold.job")

    def _stop(self, *, abort=False):
        child, self.child = self.child, None
        if child is None:
            return
        try:
            if child.poll() is None and not abort:
                self._send(["quit"])
                child.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()

    def close(self):
        try:
            self._stop()
        finally:
            self.temp.cleanup()

    def _start(self, no_fp8, log):
        if self.child is not None:
            if self.child.poll() is None and no_fp8 == self.no_fp8:
                return
            self._stop()
        env = os.environ.copy()
        if self.devices:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(self.devices)
        command = [self.binary, "-", f"--fold-bundle={self.bundles[0]}", f"--esmc-bundle={self.bundles[1]}",
                   "--fast", f"--serve={self.root}"]
        if no_fp8:
            command.append("--no-fp8")
        self.child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT if log else None,
                                      start_new_session="STRUCTPPI_GPU_PROCESS_GROUP" not in env)
        self.no_fp8 = no_fp8
        print(f"Started resident cf-ef2 pid={self.child.pid} no_fp8={no_fp8}", file=log, flush=True)

    def _request(self, inputs, output, fold, no_fp8, cancelled, log):
        # One outstanding job. A fatal native error may write .done just before _exit.
        done, report = self.root / "fold.done", self.root / "fold.log"
        for path in (done, report, self.root / "fold.job"):
            path.unlink(missing_ok=True)
        self._start(no_fp8, log)
        args = [f"--{k}={v}" for k, v in fold.metadata["parameters"].items()]
        print(f"Resident cf-ef2 pid={self.child.pid} {fold.target}", file=log, flush=True)
        self._send([str(inputs), f"--out={output}", *args])
        sample = active_sample.get()
        while not done.exists():
            if self.child.poll() is not None:
                break
            # Match the server's 2 ms queue interval between consecutive folds.
            if cancelled.wait(0.002):
                raise KeyboardInterrupt
            if sample:
                sample.poll(self.child.pid)
        message = report.read_text(encoding="utf-8", errors="replace") if report.exists() else ""
        print(message, end="", file=log, flush=True)
        if not done.exists():
            raise RuntimeError(f"cf-ef2 exited before completing the job (exit {self.child.returncode}): {message[-500:]}")
        return int(done.read_text()), message

    def predict(self, inputs, result, fold, cancelled, log):
        tokens = sum(map(len, fold.sequences))
        no_fp8 = self.fp8_limit is not None and tokens >= self.fp8_limit
        try:
            while True:
                if cancelled.is_set():
                    raise KeyboardInterrupt
                output = result / f"{config.STRUCTURE_STEM}.pdb"
                warm = self.child is not None and self.child.poll() is None and self.no_fp8 == no_fp8
                code, message = self._request(inputs, output, fold, no_fp8, cancelled, log)
                if code == 0:
                    if no_fp8:
                        fold.metadata["execution"] = FP8_FALLBACK.copy()
                    return
                self._stop(abort=True)
                if code in (-2, 130):
                    raise KeyboardInterrupt
                if no_fp8 or FP8_ERROR not in message:
                    raise RuntimeError(f"cf-ef2 exit code {code}: {message.strip()[-500:]}")
                # A warm process can shard a borderline input that fits in a
                # fresh process. _stop cleared child, so this retry runs once.
                if warm:
                    print(f"Retrying {fold.target} ({tokens} tokens) with a fresh FP8 worker", file=log, flush=True)
                    continue
                # Precision is a process flag. Learn the boundary on this GPU, never
                # assume a fixed token count or classify arbitrary CUDA errors as FP8.
                print(f"Retrying {fold.target} ({tokens} tokens) with --no-fp8", file=log, flush=True)
                self.fp8_limit = tokens
                no_fp8 = True
        except BaseException:
            self._stop(abort=True)
            raise
