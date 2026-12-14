"""Run Apple's SimpleFold2, optionally replaying its denoiser through CUDA Graphs."""

import sys
import fcntl
import json
from functools import partial
from pathlib import Path


def prepare_checkpoints(model, cache, manifest):
    from simplefold2.confidence.scorer import DEFAULT_CONFIDENCE_MODEL
    from simplefold2.model.registry import default_cache_dir
    from simplefold2.model.sf2 import resolve_model_dir

    cache = Path(cache or default_cache_dir())
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".structppi-prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        paths = [str(resolve_model_dir(name, cache_dir=cache).resolve()) for name in (model, DEFAULT_CONFIDENCE_MODEL)]
    Path(manifest).write_text(json.dumps(paths), encoding="utf-8")


def graph_sampler(base_sampler, torch, center_coords):
    class CUDAGraphSampler(base_sampler):
        @torch.no_grad()
        def sample(self, noise, batch, generator=None):
            if not noise.is_cuda:
                return super().sample(noise, batch, generator=generator)

            steps = self.sigmas.to(dtype=noise.dtype)
            gammas = [self.gamma_0 if sigma > self.gamma_min / self.sigma_data else 0.0
                      for sigma in steps[1:].tolist()]
            next_times = (1.0 / (1.0 + steps[1:])).tolist()
            sigmas = steps.to(noise.device)
            current = torch.cuda.current_stream(noise.device)
            stream = torch.cuda.Stream(device=noise.device)
            stream.wait_stream(current)
            with torch.cuda.device(noise.device), torch.cuda.stream(stream):
                try:
                    return self.replay_steps(noise, batch, generator, sigmas, gammas, next_times, stream)
                finally:
                    current.wait_stream(stream)

        def replay_steps(self, noise, batch, generator, sigmas, gammas, next_times, stream):
            coords = sigmas[0] * noise
            latent = self_cond = None
            warmed = set()
            graphs = {}
            mask = batch["atom_pad_mask"]
            for index, (gamma, next_time) in enumerate(zip(gammas, next_times)):
                previous, following = sigmas[index], sigmas[index + 1]
                if self.CoM:
                    coords = center_coords(coords, mask)
                sigma = previous * (1.0 + gamma)
                variance = (sigma**2 - previous**2).clamp(min=0.0)
                random_noise = torch.randn(coords.shape, device=coords.device, dtype=coords.dtype,
                                           generator=generator)
                noisy = coords + self.noise_scale * torch.sqrt(variance) * random_noise

                conditioned = self_cond is not None
                if index == 0 or conditioned not in warmed:
                    denoised, encoding = self._denoise(noisy, sigma, batch, latent, self_cond)
                    if index == 0:
                        latent = encoding
                    else:
                        warmed.add(conditioned)
                else:
                    if conditioned not in graphs:
                        graph = torch.cuda.CUDAGraph()
                        static_noisy, static_sigma = torch.empty_like(noisy), torch.empty_like(sigma)
                        static_cond = torch.empty_like(self_cond) if conditioned else None
                        static_noisy.copy_(noisy)
                        static_sigma.copy_(sigma)
                        if conditioned:
                            static_cond.copy_(self_cond)
                        with torch.cuda.graph(graph, stream=stream):
                            output, _ = self._denoise(static_noisy, static_sigma, batch, latent, static_cond)
                        graphs[conditioned] = (graph, static_noisy, static_sigma, static_cond, output)
                    graph, static_noisy, static_sigma, static_cond, denoised = graphs[conditioned]
                    static_noisy.copy_(noisy)
                    static_sigma.copy_(sigma)
                    if conditioned:
                        static_cond.copy_(self_cond)
                    graph.replay()

                delta = (noisy - denoised) / sigma
                coords = noisy + self.step_scale * (following - sigma) * delta
                self_cond = center_coords(denoised, mask).detach() if self._self_cond_at(next_time) else None
            return {"denoised_coords": coords}

    return CUDAGraphSampler


def main():
    engine, *args = sys.argv[1:]
    if engine == "prepare":
        prepare_checkpoints(*args)
        return 0
    try:
        from simplefold2 import cli
    except ImportError as exc:
        raise SystemExit(f"Install Apple SimpleFold2 in the selected Python environment: {exc}") from exc
    if engine == "cuda-graph":
        import torch
        from simplefold2.geometry import center_coords
        from simplefold2.model import sampler, sf2

        if not torch.cuda.is_available():
            raise SystemExit("The CUDA Graph sampler requires a CUDA-enabled PyTorch runtime and GPU.")
        sf2.build_sampler = partial(sampler.build_sampler,
                                    sampler_cls=graph_sampler(sampler.SimpleFoldSampler, torch, center_coords))
    return cli.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
