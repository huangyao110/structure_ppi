"""Bridge to the independent CUDA structure model. No torch imports in the CLI."""

import ctypes as ct
import fcntl
import hashlib
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).with_name("native")
ABI = 2
CONFIDENCE, ESMC, E1 = -1, -2, -3
INT_KEYS = {"map", "indices", "offsets", "representatives", "slots", "ranges", "global_ranges", "gather"}


def fingerprint():
    h = hashlib.sha256(Path(__file__).read_bytes())
    for path in sorted(SOURCE.glob("*.cu*")):
        h.update(path.read_bytes())
    return h.hexdigest()


def compiler():
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        root = os.getenv(variable)
        if root and (path := shutil.which(str(Path(root) / "bin/nvcc"))):
            return path
    return shutil.which("nvcc") or shutil.which("/usr/local/cuda/bin/nvcc")


@lru_cache(maxsize=4)
def build(root, nvcc, *, baseline=False):
    """Build PTX for driver JIT. The optional regression baseline uses plain attention and cuBLAS."""
    if not nvcc:
        raise RuntimeError("CUDA compiler unavailable")
    nvcc = Path(nvcc).resolve()
    spec = f"{ABI}:{fingerprint()}:{nvcc}:{nvcc.stat().st_mtime_ns}:{baseline}"
    key = hashlib.sha256(spec.encode()).hexdigest()
    cache = Path(root) / "native"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = cache / f"sf2-{key[:24]}.so"
    with (cache / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not destination.is_file():
            with TemporaryDirectory(dir=cache) as td:
                library = Path(td) / "libsf2.so"
                result = subprocess.run(
                    [
                        str(nvcc),
                        "-std=c++17",
                        "-O3",
                        *(["-DSF2_BASELINE"] if baseline else []),
                        "--shared",
                        "--cudart=shared",
                        "-Xcompiler=-fPIC",
                        "-arch=compute_75",
                        "-code=compute_75",
                        "-Xlinker",
                        "-rpath",
                        "-Xlinker",
                        str(nvcc.parent.parent / "lib64"),
                        str(SOURCE / "simplefold2.cu"),
                        "-lcublas",
                        "-lcublasLt",
                        "-o",
                        str(library),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                )
                if result.returncode:
                    raise RuntimeError(f"SimpleFold2 CUDA build failed: {result.stdout[-1200:]}")
                # Check the ABI before publishing a library for other workers.
                load(str(library))
                library.replace(destination)
    return destination


class Tensor(ct.Structure):
    _fields_ = [
        ("key", ct.c_char_p),
        ("ptr", ct.c_void_p),
        ("rows", ct.c_int),
        ("cols", ct.c_int),
        ("bf16", ct.c_int),
    ]


@lru_cache(maxsize=4)
def load(path):
    fn = ct.CDLL(str(path)).sf2_forward
    fn.restype = ct.c_char_p
    fn.argtypes = [
        ct.POINTER(Tensor),
        ct.c_int,
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(ct.c_int),
        ct.c_int,
        ct.c_float,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_float,
    ]
    return fn


def _features(arch, batch):
    """Pack immutable per-complex features once, before entering the CUDA graph."""
    import torch

    arch._combine_esm_layers(batch)
    index = batch["atom_to_token_map"].flatten().long()
    tokens, atoms = batch["restype"].shape[1], index.numel()
    if not (0 < tokens <= 16384 and 0 < atoms <= 100000):
        raise ValueError("Unsupported SimpleFold2 input size")
    if not batch["atom_pad_mask"].all().item():
        raise ValueError("SimpleFold2 requires an unpadded complex")
    if index.min().item() < 0 or index.max().item() >= tokens:
        raise ValueError("Invalid atom-to-token mapping")
    rep = batch["token_rep_atom_idxs"].flatten().long().clamp(0, atoms - 1)
    counts = torch.bincount(index, minlength=tokens)
    offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
    flags = ["is_protein", "is_rna", "is_dna", "is_ligand", "is_atomized"]
    res = torch.cat([*(batch[k].unsqueeze(-1) for k in flags), batch["restype"]], -1).float()
    token_input = torch.cat(
        [res, batch["esm_s"], batch["token_bonds_laplacian"], batch["token_chiral_feats"]], -1
    )
    ref = arch.coord_embedder(batch["ref_pos"])
    atom_flags = ["ref_charge", "ref_mask", "resolved_atom_mask", "is_atomized_atom_level"]
    atom_input = torch.cat(
        [
            ref,
            torch.zeros_like(ref),
            res[:, index],
            arch.index_embedder(index.view(1, atoms, 1)),
            *(batch[k].unsqueeze(-1) for k in atom_flags),
            batch["ref_element"],
            batch["ref_atom_name_chars"].reshape(1, atoms, -1),
        ],
        -1,
    )
    token_pos = torch.stack([batch[k] for k in ("residue_index", "entity_id", "asym_id", "sym_id")], -1)
    atom_pos = torch.cat([batch["ref_space_uid"].unsqueeze(-1), batch["ref_pos"]], -1)

    def rope(trunk, pos):
        table = trunk.blocks[0].attn.pos_embedder._build_freqs_cis(pos.float())
        return torch.view_as_real(table).reshape(pos.shape[1], 64)

    return dict(
        residue=token_input[0],
        atoms=atom_input[0],
        map=index.int(),
        representatives=rep.int(),
        offsets=offsets.int(),
        indices=index.argsort(stable=True).int(),
        token_rope=rope(arch.flow_trunk, token_pos),
        atom_rope=rope(arch.atom_encoder, atom_pos),
        log_length=batch["max_num_tokens"].float().log().reshape(1, 1),
    )


def _invoke(library, tensors, workspace, depths, steps, scale=0.0, center=False, clip=0.0):
    import torch

    device = workspace.device
    if device.type != "cuda":
        raise ValueError("Native SimpleFold2 requires CUDA")
    buffers = (Tensor * len(tensors))()
    for i, (key, tensor) in enumerate(tensors.items()):
        dtype = torch.int32 if key in INT_KEYS else torch.float32
        if steps in (ESMC, E1) and key.endswith(".weight") and tensor.ndim == 2:
            dtype = torch.bfloat16
        if (
            not tensor.numel()
            or tensor.device != device
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or not tensor.ndim
        ):
            raise ValueError(f"Invalid SimpleFold2 tensor {key}, expected contiguous {dtype} on {device}")
        width = tensor.shape[-1]
        buffers[i] = Tensor(
            key.encode(), tensor.data_ptr(), tensor.numel() // width, width, dtype == torch.bfloat16
        )
    tf32 = torch.get_float32_matmul_precision() != "highest"
    error = load(library)(
        buffers,
        len(buffers),
        workspace.data_ptr(),
        workspace.numel(),
        (ct.c_int * 4)(*depths),
        steps,
        scale,
        center,
        tf32,
        torch.cuda.current_stream(device).cuda_stream,
        clip,
    )
    if error:
        raise RuntimeError(f"SimpleFold2 CUDA: {error.decode(errors='replace')}")


def _launch(library, arch, batch, data, steps=0, scale=0.0, center=True):
    import torch

    features = _features(arch, batch)
    device = features["residue"].device
    if device.type != "cuda":
        raise ValueError("Native SimpleFold2 requires CUDA")
    n, t = features["atoms"].shape[0], features["residue"].shape[0]
    d, a = arch.hidden_size, arch.atom_hidden_size_enc
    depths = [
        len(trunk.blocks)
        for trunk in (arch.encoding_trunk, arch.atom_encoder, arch.flow_trunk, arch.atom_decoder)
    ]
    if arch.atom_hidden_size_dec != a or any(
        (trunk.mask_n_queries, trunk.mask_n_keys) != (32, 128)
        for trunk in (arch.atom_encoder, arch.atom_decoder)
    ):
        raise ValueError("Unsupported SimpleFold2 architecture")
    latent = torch.empty((t, d), device=device, dtype=torch.float32)
    flow = torch.empty_like(latent)
    tensors = dict(arch.state_dict(), **features, **data, encoding=latent, flow=flow)
    # Per-step modulation tables plus the largest live block and skip connections.
    table = (6 * (depths[1] + depths[3]) * a + 6 * depths[2] * d + 5 * a + d + 256) * max(1, steps)
    scratch = max(n * (2 * d + 12 * a), n * d + t * 12 * d)
    workspace = torch.empty(table + scratch + n * 16 + 262144, dtype=torch.float32, device=device)
    _invoke(library, tensors, workspace, depths, steps, scale, center)
    return latent.unsqueeze(0), flow.unsqueeze(0)


def forward(library, arch, positions, times, batch, self_cond=None, *, velocity=True):
    """One denoiser evaluation or a confidence trunk call at t=1."""
    import torch

    with torch.no_grad(), torch.cuda.device(positions.device):
        inputs = dict(
            positions=positions,
            times=times.reshape(1, 1),
            enabled=positions.new_tensor([float(self_cond is not None)]),
            self=self_cond if self_cond is not None else torch.zeros_like(positions),
        )
        if velocity:
            inputs["velocity"] = torch.empty_like(positions)
        latent, flow = _launch(library, arch, batch, inputs)
        return {"predict_velocity": inputs.get("velocity"), "latent": latent, "flow_latent": flow}


def sample(library, arch, sampler, noise, batch, generator=None):
    """One native call for the whole trajectory. Preserve Apple's generator consumption."""
    import torch

    with torch.no_grad(), torch.cuda.device(noise.device):
        sigmas = sampler.sigmas.to(dtype=noise.dtype, device="cpu")
        steps = len(sigmas) - 1
        previous, following = sigmas[:-1], sigmas[1:]
        sigma = previous * torch.where(
            following > sampler.gamma_min / sampler.sigma_data, 1.0 + sampler.gamma_0, 1.0
        )
        amplitude = sampler.noise_scale * (sigma.square() - previous.square()).clamp_min(0).sqrt()
        times = 1.0 / (1.0 + sigma)
        cond = torch.tensor(
            [False, *(sampler._self_cond_at(t) for t in (1.0 / (1.0 + following[:-1])).tolist())]
        )
        schedule = torch.stack(
            [sigma, amplitude, sampler.step_scale * (following - sigma), times, cond], dim=-1
        )
        draws = noise.new_empty((steps + 1, *noise.shape))
        draws[0].copy_(noise)
        for draw in draws[1:]:
            torch.randn(noise.shape, generator=generator, out=draw)
        coords = torch.empty_like(noise)
        _launch(
            library,
            arch,
            batch,
            dict(
                noise=draws,
                schedule=schedule.to(noise.device),
                times=times[:, None].to(noise.device),
                coords=coords,
            ),
            steps,
            float(sigmas[0]),
            sampler.CoM,
        )
        return {"denoised_coords": coords}


def confidence(library, head, s_trunk, flow_latent, x, feats):
    """Pair-biased attention, triangle updates and all four logit projections."""
    import torch
    from simplefold2.confidence.head import expected_value

    with torch.no_grad(), torch.cuda.device(x.device):
        tokens, d = s_trunk.shape[1:]
        atoms = x.shape[1]
        mapping = feats["atom_to_token_map"].int().flatten().contiguous()
        slots = feats["atom_to_tokatom_idx"].int().flatten().clamp(0, head.max_atoms_per_token - 1)
        if not 0 < tokens <= 4096 or mapping.min().item() < 0 or mapping.max().item() >= tokens:
            raise ValueError("Invalid confidence input dimensions")
        pos = torch.stack([feats[k] for k in ("residue_index", "entity_id", "asym_id", "sym_id")], -1)
        table = head.blocks[0].attn.pos_embedder._build_freqs_cis(pos.float())
        vals = {k: x.new_empty((1, tokens, tokens, 64)) for k in ("pae", "pde", "distogram")}
        vals["plddt"] = x.new_empty((1, atoms, 50))
        tensors = dict(
            head.state_dict(),
            **vals,
            map=mapping,
            slots=slots,
            token_rope=torch.view_as_real(table).reshape(tokens, 64),
            encoding=s_trunk.clamp(-head.clamp_s_trunk, head.clamp_s_trunk),
            flow=flow_latent,
            xyz=torch.bmm(feats["token_to_rep_atom"].float(), x),
        )
        workspace = x.new_empty(7 * tokens * tokens * 64 + 14 * tokens * d + 262144)
        _invoke(library, tensors, workspace, [len(head.blocks), 0, 0, 0], CONFIDENCE)
        return {**{k + "_logits": v for k, v in vals.items()}, "plddt": expected_value(vals["plddt"])}


def pack_plm(model, device=None):
    """Store frozen projection matrices at the dtype used by upstream autocast."""
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(device=device, dtype=torch.bfloat16)


def _rotary(position, base):
    import torch

    inv_freq = 1.0 / (base ** (torch.arange(0, 64, 2, device=position.device).float() / 64))
    angles = position.flatten().clamp_min(0).float()[:, None] * inv_freq
    return torch.cat((angles.cos(), angles.sin()), dim=1).bfloat16().float()


def _ranges(ids):
    """Contiguous spans for each packed sequence, and causal spans for E1 global layers."""
    import torch
    import torch.nn.functional as F

    index = torch.arange(ids.numel(), device=ids.device).view_as(ids)
    border = ids[:, 1:] != ids[:, :-1]
    start = torch.where(F.pad(border, (1, 0), value=True), index, 0).cummax(1).values
    stop = torch.where(F.pad(border, (0, 1), value=True), index + 1, ids.numel())
    stop = stop.flip(1).cummin(1).values.flip(1)
    local = torch.stack((start, stop), dim=-1)
    global_ = torch.stack((index[:, :1].expand_as(stop), stop), dim=-1)
    return local.flatten().int(), global_.flatten().int()


def _encode(library, model, kind, x, gather, depth, every=0, eps=0.0, clip=0.0, **features):
    width = x.shape[-1]
    prefix = ("layers.", "norm.") if kind == E1 else "transformer."
    weights = {k: v for k, v in model.named_parameters() if k.startswith(prefix)}
    states = x.new_empty((depth + 1, gather.numel(), width))
    workspace = x.new_empty(20 * x.numel() + 262144)
    _invoke(
        library,
        dict(weights, input=x.view(-1, width), gather=gather, states=states, **features),
        workspace,
        [depth, every, 0, 0],
        kind,
        scale=eps,
        clip=clip,
    )
    return states


def esmc_rows(library, model, rows):
    """Encode one batch, separating data and right padding just like ESM-C."""
    import torch

    device = model.embed.weight.device
    with torch.no_grad(), torch.cuda.device(device):
        ids = model._tokenize(rows).to(device)
        x = model.embed(ids).float()
        ranges, _ = _ranges(ids != model.tokenizer.pad_token_id)
        pos = torch.arange(ids.shape[1], device=device).expand_as(ids)
        gather = torch.arange(ids.numel(), dtype=torch.int32, device=device)
        depth = len(model.transformer.blocks)
        states = _encode(library, model, ESMC, x, gather, depth, ranges=ranges, rotary=_rotary(pos, 10000.0))
        return states[:-1].view(depth, *x.shape), states[-1].view_as(x)


def e1_states(library, model, e1_batch, e1_query_mask):
    """Save only query states across layers, never all MSA states."""
    import torch

    device = model.embed_tokens.weight.device
    cfg = model.config
    with torch.no_grad(), torch.cuda.device(device):
        ids = e1_batch["sequence_ids"].to(device)
        x = model.embed_tokens(e1_batch["input_ids"].to(device)) + model.embed_seq_id(ids.clamp_min(0))
        local, global_ = _ranges(ids)
        mask = torch.stack(list(e1_query_mask)).bool()
        sizes = mask.sum(1).tolist()
        if mask.shape != ids.shape:
            raise ValueError("Invalid E1 query mask")
        if not sum(sizes):
            return [x.new_empty((0, len(model.layers) + 1, x.shape[-1])) for _ in sizes]
        gather = mask.flatten().nonzero().flatten().to(device=device, dtype=torch.int32)
        states = _encode(
            library,
            model,
            E1,
            x.bfloat16().float(),
            gather,
            len(model.layers),
            every=cfg.global_attention_every_n_layers,
            eps=cfg.rms_norm_eps,
            clip=cfg.clip_qkv or 0.0,
            ranges=local,
            global_ranges=global_,
            rotary=_rotary(e1_batch["within_seq_position_ids"].to(device), cfg.rope_theta_within_seq),
            global_rotary=_rotary(e1_batch["global_position_ids"].to(device), cfg.rope_theta_global),
        )
        return list(states.bfloat16().transpose(0, 1).split(sizes))
