"""Compare sampling only, using a local checkpoint and synthetic or doctor inputs.

Run in the pinned SimpleFold2 runtime from a checkout with
python -m tools.benchmark_sf2_cuda --weights /path/to/model.safetensors
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from scripts import config, sf2_native
from scripts.simplefold2_backend import graph_sampler


def example(torch, model, tokens, device):
    """Generate a reproducible, unpadded, two-chain shape with five atoms per token."""
    atoms = tokens * 5
    token = torch.arange(tokens, device=device)[None]
    group = torch.arange(atoms, device=device)[None] // 5
    ones = torch.ones_like(token)
    flags = torch.ones_like(group).float()
    chain = (token >= tokens // 2).long() + 1
    features = dict(
        residue_index=token,
        entity_id=chain,
        asym_id=chain,
        sym_id=ones,
        ref_space_uid=group,
        ref_pos=torch.randn((1, atoms, 3), device=device),
        max_num_tokens=torch.tensor([tokens], device=device),
        token_rep_atom_idxs=token * 5,
        restype=torch.randn((1, tokens, 32), device=device),
        esm_s=torch.randn((1, tokens, sum(model._esm_sub_dims)), device=device),
        token_bonds_laplacian=torch.zeros((1, tokens, model.bond_dim), device=device),
        token_chiral_feats=torch.zeros((1, tokens, 4), device=device),
        atom_to_token=torch.nn.functional.one_hot(group, tokens),
        atom_to_token_map=group,
        ref_element=torch.randn((1, atoms, 128), device=device),
        ref_atom_name_chars=torch.randn((1, atoms, 4, 64), device=device),
    )
    for name in ("is_protein", "is_rna", "is_dna", "is_ligand", "is_atomized"):
        features[name] = ones if name == "is_protein" else torch.zeros_like(token)
    for name in ("ref_charge", "ref_mask", "resolved_atom_mask", "is_atomized_atom_level", "atom_pad_mask"):
        features[name] = flags
    return features, torch.randn((1, atoms, 3), device=device)


def doctor_features(cfg, seed):
    """Compute a common set of real features once, without contacting an MSA service."""
    import os
    import numpy as np
    import torch
    from simplefold2.data.query import Chain, Query
    from simplefold2.model.plm import build_embedder
    from simplefold2 import predict
    from simplefold2.processor import ProteinEmbeddingProcessor

    chains = [
        Chain(molecule_type="protein", chain_ids=[key], sequence=seq)
        for key, seq in zip("AB", config.DOCTOR_SAMPLE_CHAINS.values(), strict=True)
    ]
    built = predict.build_structure(Query("doctor", chains))
    base = predict.model_inputs(
        predict.featurize({"atom_array": built["atom_array"], "extra_info": built["extra_info"]})
    )
    base.update(predict.sample_msa_inputs(base, {}, np.random.default_rng(seed)))
    embedder = build_embedder(
        cfg["plm"]["protein_lm"],
        esmc_source=os.environ.get("SIMPLEFOLD2_ESMC"),
        e1_source=os.environ.get("SIMPLEFOLD2_E1"),
    )
    # Use upstream encoders and match their BF16 autocast projection dtype.
    for sub in embedder.embedders:
        encoder = sub.model.transformer if isinstance(sub, predict.ESMCEmbedder) else sub.model.model
        sf2_native.pack_plm(encoder, "cuda")
    embedder.eval().cuda()

    processor = ProteinEmbeddingProcessor(device=torch.device("cuda"), embedder=embedder, **cfg["processor"])
    return processor.preprocess_inference(base)


def benchmark(
    model,
    params,
    library,
    tokens,
    repeats,
    steps,
    seed,
    baseline_precision="medium",
    native_precision="medium",
    features=None,
):
    import torch
    from simplefold2.geometry import center_coords
    from simplefold2.model.sampler import SimpleFoldSampler, build_sampler

    torch.manual_seed(seed)
    device = next(model.parameters()).device
    if features is None:
        features, noise = example(torch, model, tokens, device)
    else:
        tokens = features["restype"].shape[1]
        noise = torch.randn_like(features["coords"])
    initial_rng = torch.cuda.get_rng_state(device)
    graph = graph_sampler(SimpleFoldSampler, torch, center_coords)
    times = {"reference": [], "cuda-graph": [], "native": []}
    outputs = {}
    rng_states = {}
    # Rotate the order to distribute clock variation between implementations.
    for i in range(repeats + 1):
        names = list(times)
        for name in names[i % 3 :] + names[: i % 3]:
            torch.set_float32_matmul_precision(native_precision if name == "native" else baseline_precision)
            cls = graph if name == "cuda-graph" else SimpleFoldSampler
            sampler = build_sampler(sampler_cls=cls, progress=False, num_timesteps=steps, **params)
            sampler.setup(model)
            rng = torch.Generator(device=device).set_state(initial_rng)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            if name == "native":
                out = sf2_native.sample(library, model, sampler, noise, dict(features), rng)
            else:
                out = sampler.sample(noise, dict(features), generator=rng)
            torch.cuda.synchronize(device)
            times[name].append(time.perf_counter() - start)
            outputs[name] = out["denoised_coords"].cpu()
            rng_states[name] = rng.get_state()
            if not torch.isfinite(outputs[name]).all():
                raise RuntimeError(f"Nonfinite output from {name}")
    if not all(torch.equal(rng_states["reference"], s) for s in rng_states.values()):
        raise RuntimeError("Changed random number stream")
    medians = {key: statistics.median(values[1:]) for key, values in times.items()}
    delta = (outputs["native"] - outputs["reference"]) * sampler.sigma_data
    centered = delta - delta.mean(dim=1, keepdim=True)
    return dict(
        tokens=tokens,
        atoms=noise.shape[1],
        steps=steps,
        seed=seed,
        first_s={key: item[0] for key, item in times.items()},
        runs_s={key: item[1:] for key, item in times.items()},
        median_s=medians,
        speedup_vs_reference=medians["reference"] / medians["native"],
        speedup_vs_graph=medians["cuda-graph"] / medians["native"],
        rms_component_angstrom=delta.square().mean().sqrt().item(),
        max_component_angstrom=delta.abs().max().item(),
        centered_rms_angstrom=centered.square().sum(dim=-1).mean().sqrt().item(),
        graph_max_diff=(outputs["reference"] - outputs["cuda-graph"]).abs().max().item(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--version", choices=config.SF2_VARIANTS, default="155m")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--tokens", type=int, nargs="+", default=[32, 128])
    inputs.add_argument(
        "--doctor", action="store_true", help="Use the two built-in chains and both pretrained PLMs"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--baseline-precision",
        choices=("medium", "highest"),
        default="medium",
        help="medium uses the previous production setting for Apple and CUDA Graph",
    )
    parser.add_argument("--native-precision", choices=("medium", "highest"), default="medium")
    parser.add_argument("--build-dir", type=Path, default=Path.home() / ".cache/structppi")
    args = parser.parse_args()

    import torch
    from safetensors.torch import load_file
    from simplefold2.model.build import build_architecture, load_config
    from simplefold2.model.sf2 import load_weights

    if min(args.tokens + [args.steps, args.repeats]) < 1:
        parser.error("Expected positive tokens, repeats and steps")
    torch.set_float32_matmul_precision(args.baseline_precision)
    torch.manual_seed(args.seed)
    name = config.SF2_VARIANTS[args.version].replace("simplefold2_", "sf2_")
    cfg = load_config(name)
    features = doctor_features(cfg, args.seed) if args.doctor else None
    torch.cuda.empty_cache()
    with torch.device("meta"):
        model = build_architecture(cfg)
    state = load_weights(args.weights) if args.weights.is_dir() else load_file(str(args.weights))
    model.load_state_dict(state, strict=True, assign=True)
    model.requires_grad_(False).eval().cuda()
    started = time.perf_counter()
    lib = sf2_native.build(args.build_dir, sf2_native.compiler())
    print(
        json.dumps(
            dict(
                stage="sampler",
                features="doctor" if args.doctor else "synthetic",
                version=args.version,
                device=torch.cuda.get_device_name(),
                precision=args.native_precision,
                baseline_precision=args.baseline_precision,
                torch=torch.__version__,
                build_or_lookup_s=time.perf_counter() - started,
                source=sf2_native.fingerprint(),
            )
        ),
        flush=True,
    )
    for tokens in [None] if args.doctor else args.tokens:
        print(
            json.dumps(
                benchmark(
                    model,
                    cfg["sampler"],
                    lib,
                    tokens,
                    args.repeats,
                    args.steps,
                    args.seed,
                    args.baseline_precision,
                    args.native_precision,
                    features,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
