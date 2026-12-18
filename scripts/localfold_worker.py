"""Single-device LocalFold inference using the shared cf-* --serve protocol."""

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


class LocalFoldWorker:
    """Keep one checkpoint loaded and send one complex at a time."""

    @classmethod
    def create(cls, binary, weights, devices, model):
        if devices and len(devices) > 1:
            return None  # --serve does not support sharded inference.
        tool = config.MODELS[model].binary.removeprefix("cf-") + "-featurise"
        tools = binary.parent / "cpp" / "featurise"
        fetch, features = tools / "fetch-weights", tools / tool
        if not (os.access(fetch, os.X_OK) and os.access(features, os.X_OK)):
            # The wheel selects its featuriser by argv[0].
            fetch, features = binary.with_name("cf-fetch"), None
            if not os.access(fetch, os.X_OK):
                return None
        return cls(binary, weights, devices, model, fetch, features, tool)

    def __init__(self, binary, weights, devices, model, fetch, features, tool):
        self.binary = binary
        self.weights = weights
        self.devices = devices
        self.model = model
        self.spec = config.MODELS[model]
        self.fetch = fetch
        self.temp = TemporaryDirectory(prefix=f"structppi-{model}-")
        self.root = Path(self.temp.name).resolve()
        self.features = features or self.root / tool
        if features is None:
            self.features.symlink_to(fetch)
        self.bundles = None
        self.child = None
        self.no_fp8 = False
        self.contacts_only = False

    def load_bundles(self, log):
        if self.bundles is not None:
            return
        key = self.spec.checkpoint
        result = subprocess.run([self.fetch, f"--weights-dir={self.weights}", key],
                                stdout=subprocess.PIPE, stderr=log, text=True, errors="replace")
        prefix = f"{key}: "
        paths = [line.removeprefix(prefix) for line in result.stdout.splitlines() if line.startswith(prefix + "/")]
        expected = 2 if self.spec.binary == "cf-ef2" else 1
        if result.returncode or len(paths) != expected or not all(Path(p).is_dir() for p in paths):
            raise RuntimeError(f"Cannot resolve {self.model} bundles under {self.weights}: {result.stdout[-500:]}")
        self.bundles = paths

    def prepare(self, directory, flags, log, fold):
        """Only AF2 draws MSA rows using the prediction seed during featurisation."""
        name = "input"
        if self.spec.binary == "cf-af2":
            name += f"-{fold.seed}"
            options = [f"--bundle={self.bundles[0]}",
                       *(f"--{k}={v}" for k, v in fold.metadata["parameters"].items())]
        elif self.spec.binary == "cf-af3":
            options = ["--no-weights", f"--family={self.spec.checkpoint}"]
        else:
            options = [f"--fold-bundle={self.bundles[0]}"]
        ccd = self.weights / "ccd" / "components.cif"
        if self.spec.binary != "cf-af2" and ccd.is_file():
            options.append(f"--ccd={ccd}")
        command = [self.features, name, *options, *flags]
        result = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT if log else None)
        if result.returncode:
            raise RuntimeError(f"{self.features.name} exit code {result.returncode}")
        return directory / name

    def _send(self, lines):
        if any("\n" in s or "\r" in s for s in lines):
            raise ValueError("Invalid newline in LocalFold job path or argument")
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
        if self.spec.binary == "cf-ef2":
            options = [f"--fold-bundle={self.bundles[0]}", f"--esmc-bundle={self.bundles[1]}"]
        else:
            options = [f"--bundle={self.bundles[0]}"]
            if self.spec.binary == "cf-af3":
                options.extend([f"--family={self.spec.checkpoint}", "--fold"])
        command = [self.binary, "-", *options, "--fast", f"--serve={self.root}"]
        if self.contacts_only:
            command.append("--contacts-only")
        if no_fp8:
            command.append("--no-fp8")
        self.child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT if log else None,
                                      start_new_session="STRUCTPPI_GPU_PROCESS_GROUP" not in env)
        self.no_fp8 = no_fp8
        detail = f"no_fp8={no_fp8}" if self.spec.binary == "cf-ef2" else f"model={self.model}"
        print(f"Started resident {self.spec.binary} pid={self.child.pid} {detail}", file=log, flush=True)

    def _request(self, inputs, output, fold, no_fp8, cancelled, log, seeds=None):
        # One outstanding job. A fatal native error may write .done just before _exit.
        done, report = self.root / "fold.done", self.root / "fold.log"
        for path in (done, report, self.root / "fold.job"):
            path.unlink(missing_ok=True)
        self._start(no_fp8, log)
        params = fold.metadata["parameters"].copy()
        if self.spec.binary == "cf-af2":
            params = {"recycles": params["recycles"]}
        elif self.spec.binary == "cf-af3":
            # Keep the conformer seed at its default. --seeds controls sampling.
            del params["seed"]
            params["seeds"] = ",".join(map(str, seeds or [fold.seed]))
        args = [f"--{k}={v}" for k, v in params.items()]
        print(f"Resident {self.spec.binary} pid={self.child.pid} {fold.target}", file=log, flush=True)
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
            raise RuntimeError(f"{self.spec.binary} exited before completing the job "
                               f"(exit {self.child.returncode}): {message[-500:]}")
        return int(done.read_text()), message

    def output_path(self, result):
        if self.contacts_only:
            return result / config.CONTACT_FILENAME
        return result / f"{config.STRUCTURE_STEM}.{self.spec.output_format}"

    def predict(self, inputs, result, fold, cancelled, log, *, seeds=None):
        if cancelled.is_set():
            raise KeyboardInterrupt
        output = self.output_path(result)
        try:
            code, message = self._request(inputs, output, fold, False, cancelled, log, seeds)
            if code in (-2, 130):
                raise KeyboardInterrupt
            if code:
                raise RuntimeError(f"{self.spec.binary} exit code {code}: {message.strip()[-500:]}")
        except BaseException:
            self._stop(abort=True)
            raise
