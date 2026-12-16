"""ESMFold2-specific handling of the LocalFold sharded triangle FP8 limitation."""

if __package__:
    from . import config
    from .localfold_worker import LocalFoldWorker
else:
    import config
    from localfold_worker import LocalFoldWorker


FP8_ERROR = "sharded triangle: the FP8 GEMM takes the outgoing (TN) form only"
FP8_FALLBACK = {"no_fp8": True, "reason": "sharded_triangle"}


class Ef2Worker(LocalFoldWorker):
    fp8_limit = None

    @classmethod
    def create(cls, binary, weights, devices, model="esmfold2"):
        return super().create(binary, weights, devices, model)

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
