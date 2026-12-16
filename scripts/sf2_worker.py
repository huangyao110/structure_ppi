"""Reuse one SimpleFold2 predictor for successive batches on a dedicated GPU."""

import json
import os
import socket
import sys
from functools import partial


def serve(channel, run, queries, out_dir, **options):
    """The first batch is supplied by Apple's CLI. Only batch inputs vary thereafter."""
    with channel.makefile("rb") as requests:
        while True:
            try:
                results = run(queries, out_dir, **options)
                failed = any("error" in result for result in results.values())
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"SimpleFold2 batch failed: {exc}", file=sys.stderr, flush=True)
                failed = True
            channel.sendall(b"1" if failed else b"0")
            line = requests.readline()
            if not line:
                return {}
            queries, out_dir, options["seeds"], options["msa_mode"] = json.loads(line)


def main():
    # Keep model imports in the isolated interpreter. Use the same CLI, model
    # loaders, native kernels and artifact writers as a standalone prediction.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from simplefold2 import predict
    import simplefold2_backend

    descriptor = os.environ.pop("_STRUCTPPI_SF2_FD", None)
    channel = socket.socket(fileno=int(descriptor)) if descriptor is not None else None
    steps = None
    if sys.argv[1] == "--sf-steps":
        steps = int(sys.argv[2])
        del sys.argv[1:3]

    class Worker(predict.Predictor):
        resident_worker = channel is not None

        def __init__(self, model, **kwargs):
            super().__init__(model, **kwargs)
            if steps:
                model.config["sampler"] = dict(model.config["sampler"], num_timesteps=steps)
                model.set_sampler(**model.config["sampler"])
                model.sampler.progress = False
            if channel is not None:
                # Bind the concrete backend's run method, including native staging.
                self.run = partial(serve, channel, self.run)

    predict.Predictor = Worker
    try:
        return simplefold2_backend.main()
    finally:
        if channel is not None:
            channel.close()


if __name__ == "__main__":
    raise SystemExit(main())
