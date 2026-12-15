"""SimpleFold2 worker. Keep all model imports and runtime changes process-local."""

import sys
import fcntl
import json
import os
import shutil
from functools import partial
from pathlib import Path

if __package__:
    from . import sf2_batch, sf2_native
else:
    import sf2_batch
    import sf2_native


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


def configure_predictor(engine, library=None):
    """Stage frozen weights on the active device and bind the native kernels when available."""
    import torch
    from simplefold2 import predict

    class Predictor(predict.Predictor):
        def __init__(self, model, **kwargs):
            super().__init__(model, **kwargs)
            self.host_weights = {}
            self.use_bf16 = torch.cuda.get_device_capability(self.device)[0] >= 8
            self.native_plm = library is not None and self.use_bf16
            self.stages = {"plm": model.embedder, "trunk": model.arch, "confidence": self.confidence_model}
            self.sizes = {key: predict._module_gib(module) for key, module in self.stages.items() if module is not None}
            if self.use_bf16:
                # Account for the packed PLM projections before the first transfer.
                for encoder in self._encoders():
                    self.sizes["plm"] -= sum(m.weight.numel() * (m.weight.element_size() - 2)
                                             for m in encoder.modules() if isinstance(m, torch.nn.Linear)) / 2**30
            if self.native_plm and self.esmc is not None:
                encoder = self.esmc.model
                self.esmc._forward_rows = partial(sf2_native.esmc_rows, library, encoder)
                self.esmc._forward_joined = lambda sequence: self.esmc._forward_rows([sequence])
            if self.native_plm and self.e1 is not None:
                encoder = self.e1.model.model
                self.e1._query_states = partial(sf2_native.e1_states, library, encoder)
            if not self.offload_plm and self.native_plm:
                self._pack_encoders()
            if library and self.confidence_model is not None:
                arch = self.confidence_model.arch
                arch.forward = partial(sf2_native.forward, library, arch, velocity=False)
                head = self.confidence_model.head
                head.forward = partial(sf2_native.confidence, library, head)

        staged = None

        def run(self, queries, out_dir, **kwargs):
            if isinstance(queries, (str, Path)):
                queries = predict.load_queries(queries)
            seeds = kwargs.get("seeds")
            # StructPPI emits explicit seeds, protein-only JSON and fresh output
            # directories. Leave other inputs to the upstream sequential loop.
            if (library and self.offload_plm and self.confidence_model is not None and seeds
                    and isinstance(queries, list) and len(queries) > 1
                    and all(c.molecule_type == "protein" for q in queries for c in q.chains)
                    and not any((Path(out_dir)/q.name).exists() for q in queries)):
                queries = sf2_batch.staged_queries(self, queries, Path(out_dir), seeds,
                                                   kwargs.get("msa_mode", "auto"), kwargs.get("force", False))
            return super().run(queries, out_dir, **kwargs)

        def run_query(self, query, qdir, *args, **kwargs):
            if self.staged is None:
                return super().run_query(query, qdir, *args, **kwargs)
            if isinstance(self.staged, Exception):
                raise self.staged
            return next(self.staged)

        def _run_metadata(self, msa_mode):
            result = super()._run_metadata(msa_mode)
            result["structure_engine"] = engine
            result["encoder_engine"] = "structppi-cuda" if self.native_plm else "torch"
            if library:
                result["cuda_source"] = sf2_native.fingerprint()
            return result

        def _encoders(self):
            if self.esmc is not None:
                yield self.esmc.model.transformer
            if self.e1 is not None:
                yield self.e1.model.model

        def _pack_encoders(self):
            for encoder in self._encoders():
                sf2_native.pack_plm(encoder, self.device)

        def _resident(self, phase, n_tokens):
            # Reuse any weights that fit across phases. Reserve space for
            # activations and account for other processes on the same GPU.
            free, _ = torch.cuda.mem_get_info(self.device)
            available = (free + torch.cuda.memory_reserved(self.device)) / 2**30
            plm, trunk = predict._activations_gib(self.model, n_tokens)
            if phase == "confidence":
                need = predict.estimate_confidence_memory_gib(self.model, self.confidence_model,
                                                             n_tokens, offload_plm=True)
            else:
                need = self.sizes[phase] + (plm if phase == "plm" else trunk) + 1.
            keep = {self.stages[phase]}
            for key, module in self.stages.items():
                if module not in keep and module in self.host_weights and need + self.sizes[key] < 0.9 * available:
                    keep.add(module)
                    need += self.sizes[key]
            return keep

        def _place(self, phase, n_tokens):
            # Keep the original CPU mappings. Copying frozen weights back after
            # every phase would allocate another full checkpoint in host RAM.
            if not self.offload_plm:
                return
            active = self.stages[phase]
            keep = self._resident(phase, n_tokens)
            for module in list(self.host_weights):
                if module not in keep:
                    module.load_state_dict(self.host_weights.pop(module), assign=True)
                    module.cpu()  # restore nonpersistent buffers as well
            if active not in self.host_weights:
                self.host_weights[active] = active.state_dict()
                try:
                    if phase == "plm" and self.use_bf16:
                        self._pack_encoders()
                    active.to(self.device)
                except Exception:
                    active.load_state_dict(self.host_weights.pop(active), assign=True)
                    active.cpu()
                    raise

    predict.Predictor = Predictor


def configure_native(library):
    """Adapt Apple's input and result handlers to the native CUDA network."""
    from simplefold2.model import sampler, sf2

    sf2_native.load(library)

    class NativeSampler(sampler.SimpleFoldSampler):
        def setup(self, model):
            super().setup(model)
            self.arch = model

        def sample(self, noise, batch, generator=None):
            return sf2_native.sample(library, self.arch, self, noise, batch, generator)

    sf2.build_sampler = partial(sampler.build_sampler, sampler_cls=NativeSampler)
    configure_predictor("structppi-cuda", library)


def main():
    engine, *args = sys.argv[1:]
    if engine == "prepare":
        prepare_checkpoints(*args)
        return 0
    try:
        from simplefold2 import cli
    except ImportError as exc:
        raise SystemExit(f"SimpleFold2 runtime import failed: {exc}") from exc
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    if engine == "native":
        library, *args = args
        configure_native(library)
        # Native atom attention does not use FlexAttention or Triton.
        args.extend(["--atom-attention", "sdpa"])
    elif engine == "cuda-graph":
        from simplefold2.geometry import center_coords
        from simplefold2.model import sampler, sf2

        if not torch.cuda.is_available():
            raise SystemExit("The CUDA Graph sampler requires a CUDA-enabled PyTorch runtime and GPU.")
        configure_predictor(engine)
        sf2.build_sampler = partial(sampler.build_sampler,
                                    sampler_cls=graph_sampler(sampler.SimpleFoldSampler, torch, center_coords))
    elif engine == "reference":
        if ("--offload-plm" in args and torch.cuda.is_available()
                and ("--device" not in args or args[args.index("--device") + 1].startswith("cuda"))):
            configure_predictor(engine)
    else:
        raise SystemExit(f"Unknown SimpleFold2 engine: {engine}")
    if engine != "native" and not (os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")):
        args.extend(["--atom-attention", "sdpa"])
    return cli.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
