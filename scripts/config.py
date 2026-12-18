"""Project defaults, backend sources, and on-disk result layout."""

import json
import os
from dataclasses import dataclass
from pathlib import Path


__version__ = "0.10.0"
PROJECT_URL = "https://github.com/huangyao110/structure_ppi"
UPDATE_BRANCH = "main"


# MSA and environment setup
COLABFOLD_MSA_URL = "https://api.colabfold.com"
DEEPFOLD_MSA_URL = "https://plmmsa.deepfold.org/v2/colabfold/plmmsa"
MSA_SERVER_URL = COLABFOLD_MSA_URL
MSA_FALLBACK_URL = DEEPFOLD_MSA_URL
MSA_SERVER_ENV = "MMSEQS_SERVICE_HOST_URL"
MSA_USERNAME_ENV = "STRUCTPPI_MSA_USERNAME"
MSA_PASSWORD_ENV = "STRUCTPPI_MSA_PASSWORD"
MSA_POLL_SECONDS = 60
MSA_REQUEST_TIMEOUT = 30
MSA_WORKERS = 4
MSA_TIMEOUT = 3600
MSA_HASH_DEPTH = 2

CORE_PACKAGES = ("biopython", "numpy", "pandas", "tqdm", "matplotlib", "seaborn", "msgspec>=0.19",
                 "uv>=0.8", "gemmi>=0.7,<0.8")
RUNTIME_HOME = Path("~/.local/share")
RUNTIME_DIRNAME = "structppi-tools"
RUNTIME_FILENAME = "runtime.json"
CREATE_ALIASES = ("creat", "check")
CONDA_FORGE_CHANNEL = "conda-forge"
CUDA_DIR_ENV = "COLABFOLD_CUDA_DIR"
PROTENIX_DIR_ENV = "STRUCTPPI_PROTENIX_CUDA_DIR"
CUDA_REPOSITORY = "https://github.com/sokrypton/colabfold-cuda.git"
CUDA_REVISION = "d136a12e8f5b71f02815318601f29fe069fb5177"
CUDA_TOOLKIT_MIN_VERSION = (12, 1)
CUDA_TOOLKIT_BLACKWELL_MIN_VERSION = (12, 8)
CUDA_TOOLKIT_CONDA_RELEASES = ("12.8.1", "12.6.3", "12.4.1", "12.2.2", "12.1.1")
MANAGED_CUDA_TOOLKITS_DIR = "cuda-toolkit"
CUDA_TOOLKIT_INSTALL_GUIDE = "https://docs.nvidia.com/cuda/cuda-installation-guide-linux/"
WEIGHTS_DIR = Path("~/weights/structppi")
WEIGHTS_ENV = "STRUCTPPI_WEIGHTS_DIR"
WEIGHTS_FILE = "weights-dir"
WEIGHTS_HELP = f"统一模型权重目录，默认 {WEIGHTS_DIR}，可用 {WEIGHTS_ENV} 覆盖"


def environment_dir():
    selected = os.environ.get("STRUCTPPI_ENV_DIR")
    data = Path(os.environ.get("XDG_DATA_HOME") or RUNTIME_HOME)
    return (Path(selected) if selected else data / RUNTIME_DIRNAME).expanduser().resolve()


def weights_dir(explicit=None, env_dir=None):
    """Use the same location in CLI processes, managed workers and pip installs."""
    value = explicit or os.environ.get(WEIGHTS_ENV)
    if not value:
        file = (env_dir or environment_dir()) / WEIGHTS_FILE
        try:
            value = file.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            value = WEIGHTS_DIR
        else:
            if not Path(value).is_absolute():
                raise ValueError(f"Invalid weights directory in {file}")
    return Path(value).expanduser().resolve()


def sf2_cache(args):
    override = getattr(args, "cache_dir", None) or getattr(args, "weights_dir", None)
    env_dir = getattr(args, "env_dir", None) or environment_dir()
    if not override and not os.getenv(WEIGHTS_ENV) and not (env_dir / WEIGHTS_FILE).exists():
        override = os.getenv("SIMPLEFOLD2_CACHE")
    return weights_dir(override, env_dir)


def hub_environment(root):
    # Keep authentication in its normal location. Only model data belongs here.
    env = {"HF_HUB_CACHE": str(root), "HUGGINGFACE_HUB_CACHE": str(root), "HF_XET_CACHE": str(root / ".xet")}
    for legacy in ("TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE"):
        if legacy in os.environ:
            env[legacy] = str(root)
    return env


DOCTOR_DEFAULT_MODEL = "af2m"
DOCTOR_RESULTS_DIR = "doctor-results"
DOCTOR_SAMPLE_CHAINS = {"query": "AEKLAEELAKKLAE", "target": "GSVTQANLSTGQVA"}


@dataclass(frozen=True)
class Model:
    name: str
    release: str
    source: str
    binary: str | None
    checkpoint: str
    output_format: str
    weight_files: tuple[str, ...]
    inference_defaults: dict[str, int]
    backend: str = "colabfold-cuda"
    score_fields: tuple[str, ...] = ()
    supports_msa: bool = True
    python_model: str | None = None
    aliases: tuple[str, ...] = ()
    provider: str = ""

    @property
    def version(self) -> str:
        label = f"{self.name}, {self.release}"
        return f"{label} ({self.provider})" if self.provider else label


AF3_BUNDLE = "https://huggingface.co/sokrypton/af3-any-model/tree"
PROTENIX_MINI_SHA256 = "3e90697fecfd574bba945cdec97d048ddd6c7ca9c9b34e72ea46294adff8b7c8"
AF3_INFERENCE_DEFAULTS = {"seed": 42, "recycles": 3, "steps": 200, "samples": 1}
RANKING_FIELDS = ("ranking_score", "has_clash", "fraction_disordered")
SIMPLEFOLD2 = "simplefold2"
SF2_REVISION = "68e42288b5b29967f73e1bb71b0d34f06ce602e8"
SF2_PACKAGE = f"simplefold2 @ git+https://github.com/apple-aiml-research/ml-simplefold.git@{SF2_REVISION}"
# Match the revisions selected by Apple's pinned release.
SF2_LANGUAGE_MODELS = {
    "SIMPLEFOLD2_ESMC": ("biohub/ESMC-6B", "89c554c46a44d825fbfbe3ce2a6bdc539770bdaa"),
    "SIMPLEFOLD2_E1": ("Profluent-Bio/E1-600m", "52d959fb87a609d15cf223a485127b29ed5c382a"),
}
SF2_VARIANTS = {
    "3b": "simplefold2_3b", "3b-pdbonly": "simplefold2_3b_pdbonly",
    "850m": "simplefold2_850m", "410m": "simplefold2_410m", "155m": "simplefold2_155m",
}


def snapshot_ready(folder):
    """A partially downloaded sharded checkpoint must not count as installed."""
    index = folder / "model.safetensors.index.json"
    try:
        names = (set(json.loads(index.read_text())["weight_map"].values()) if index.exists()
                 else {"model.safetensors"})
        return bool(names) and all(Path(name).name == name and (folder / name).is_file()
                                   and (folder / name).stat().st_size for name in (*names, "config.json"))
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return False


def hub_snapshot(root, repo, revision=None):
    """Resolve an installed Hub snapshot without contacting the network."""
    directory = root / ("models--" + repo.replace("/", "--"))
    if not revision:
        try:
            revision = (directory / "refs" / "main").read_text().strip()
        except FileNotFoundError:
            return None
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        return None
    return directory / "snapshots" / revision


def esm_snapshot(root, repo):
    # A pinned Hub download has no refs/main. Keep existing user-supplied snapshots usable.
    if revision := ESM_PYTHON_REVISIONS.get(repo):
        folder = hub_snapshot(root, repo, revision)
        if folder.is_dir():
            return folder
    return hub_snapshot(root, repo)


def esm_sources(root, model, esmc=None, ccd=None):
    """Prefer complete local releases. Keep explicit directories and custom model IDs."""
    if not esmc and model in {MODELS[m].python_model for m in ESMFOLD2_MODELS}:
        shared = hub_snapshot(root, *SF2_LANGUAGE_MODELS["SIMPLEFOLD2_ESMC"])
        if shared and snapshot_ready(shared):
            esmc = str(shared)
    if not Path(model).expanduser().is_dir():
        if not ccd:
            dictionary = esm_snapshot(root, ESMFOLD2_PYTHON_MODEL)
            if dictionary and (dictionary / "ccd.pkl").is_file():
                ccd = str(dictionary)
        folder = esm_snapshot(root, model)
        if folder and snapshot_ready(folder) and (ccd or (folder / "ccd.pkl").is_file()):
            model = str(folder)
    return model, esmc, ccd


def sf2_checkpoint(value: str) -> str:
    """Short names select Apple releases. Keep explicit local paths case-sensitive."""
    key = value.lower().replace("_", "-").removeprefix("simplefold2-")
    return SF2_VARIANTS.get(key, value)


def checkpoint_name(model, args):
    if model == SIMPLEFOLD2:
        return args.sf_model
    spec = MODELS[model]
    if spec.python_model and getattr(args, "backend", None) == "python":
        return getattr(args, "esm_model", None) or spec.python_model
    return spec.checkpoint


def validate_model_checkpoint(model, checkpoint):
    """A fixed native model identifier must describe the weights used in its report."""
    spec = MODELS.get(model)
    if spec and spec.binary and not spec.python_model and checkpoint != spec.checkpoint:
        raise ValueError(f"Recorded checkpoint {checkpoint} for {model}, expected {spec.checkpoint}")


def _af2(*, multimer: bool) -> Model:
    """The two checkpoints share a binary, but have distinct LocalFold bundles."""
    if multimer:
        family, folder = "multimer", "model-multimer"
        name, release = "AlphaFold-Multimer", "v3 model 1 INT5"
        revision, checkpoint = "b61b5a3ed56470025daeac7986f884bb5451d2fd", "model_1_multimer_v3"
    else:
        family, folder = "monomer", "model"
        name, release = "AlphaFold2 Monomer", "pTM model 1 INT5"
        revision, checkpoint = "8a8aa55554b71e8e867a197e84f382cad3f444ad", "model_1_ptm"
    files = [f"{folder}/weights-{index:02d}.int5.bin" for index in range(8)]
    if not multimer:
        files.append(f"{folder}/weights-08.f32.bin")
    return Model(
        name, release, f"https://huggingface.co/sokrypton/localfold/tree/{revision}/af2-{family}-int5",
        "cf-af2", checkpoint, "pdb", (*files, f"{folder}/manifest.json"),
        {"seed": 0, "recycles": 3, "max-msa": 512, "max-extra": 1024}, provider="Google DeepMind",
    )


def _esmfold2(*, revised=False, fast=False):
    """LocalFold publishes the 2.1 trunks as int8 and shares ESM-C 6B across all four."""
    revision = ("a6d5b4833d57d5707dd1c22653e9de9e5da186be" if revised else
                "6527d516857d9006063536809505951e2c30df9f")
    release = "2.1" if revised else "2"
    suffix = "-Fast" if fast else ""
    name = f"ESMFold{release}{suffix}"
    checkpoint = f"ef{release}{suffix.lower()}"
    bundle = ("esmfold2_1" if revised else "esmfold2") + ("_fast" if fast else "")
    stem = f"af3am-{bundle}/{bundle}"
    trunk = stem + (".int8.bin.zst" if revised else ".bin.zst")
    return Model(
        name, f"{release} (ESM-C 6B)", f"{AF3_BUNDLE}/{revision}/esmfold2",
        "cf-ef2", checkpoint, "pdb", (trunk, f"{stem}.lm.npz", "af3am-esmc/esmc.bin.zst"),
        {"seed": 0, "passes": 4, "steps": 200}, supports_msa=not fast, python_model=f"biohub/{name}",
        aliases=(checkpoint, f"esmfoldv{release}{suffix.lower()}"), provider="Biohub",
    )


DEFAULT_SCREEN_MODEL = SIMPLEFOLD2
CONTACT_MODELS = ("protenix-mini", "esmfold2.1-fast")
MODELS = {
    "protenix-v2": Model(
        "Protenix", "v2",
        f"{AF3_BUNDLE}/98f787eacd6e49cdba88e044622773a8702f03fe/protenix",
        "cf-af3", "protenix2", "cif", ("af3am-protenix2/protenix2.int8.bin.zst",),
        {"seed": 42, "recycles": 9, "steps": 200, "samples": 5}, score_fields=RANKING_FIELDS,
        aliases=("ptx", "ptx2", "ptx2.0", "protenix2"), provider="ByteDance",
    ),
    "protenix-mini": Model(
        "Protenix Mini", "v0.5.0",
        f"{AF3_BUNDLE}/e469ca1e7cb5c2fe0a86d80aeb873b2f4ded5438/protenix",
        "cf-af3", "protenix_mini", "cif", ("af3am-protenix_mini/protenix_mini.int8.bin.zst",),
        {"seed": 42, "recycles": 3, "steps": 5, "samples": 5}, score_fields=RANKING_FIELDS,
        aliases=("ptxm",), provider="ByteDance",
    ),
    "opendde-v2": Model(
        "OpenDDE", "2.0.0",
        f"{AF3_BUNDLE}/73fab36883c193147799069fe40ce9d3b7eb0b10/opendde",
        "cf-af3", "opendde_v2", "cif", ("af3am-opendde_v2/opendde_v2.int8.bin.zst",),
        {**AF3_INFERENCE_DEFAULTS}, score_fields=RANKING_FIELDS, provider="Aureka",
    ),
    "mol-1": Model(
        "Mol-1", "1",
        f"{AF3_BUNDLE}/1b41e3337b861081c321420c3f4a40ff9e2a6044/mol1",
        "cf-af3", "mol1", "cif", ("af3am-mol1/mol1.int8.bin.zst",),
        {**AF3_INFERENCE_DEFAULTS}, score_fields=RANKING_FIELDS, provider="Molence Bio",
    ),
    "af2": _af2(multimer=False),
    "af2m": _af2(multimer=True),
    "esmfold2": _esmfold2(),
    "esmfold2.1": _esmfold2(revised=True),
    "esmfold2-fast": _esmfold2(fast=True),
    "esmfold2.1-fast": _esmfold2(revised=True, fast=True),
    "boltz-2": Model(
        "Boltz-2", "2",
        f"{AF3_BUNDLE}/ba282d31e471ec044458e8653dcbbe22150ff346/boltz2",
        "cf-af3", "boltz2", "cif", ("af3am-boltz2/boltz2.int8.bin.zst",),
        {**AF3_INFERENCE_DEFAULTS}, score_fields=RANKING_FIELDS,
    ),
    SIMPLEFOLD2: Model(
        "SimpleFold2", "2 (3B)",
        "https://github.com/apple-aiml-research/ml-simplefold",
        None, SF2_VARIANTS["3b"], "cif", (), {"seed": 42}, backend="simplefold2",
        score_fields=RANKING_FIELDS + ("gpde", "complex_iplddt", "complex_ipde"),
        aliases=("sf2", "simplefoldv2", "simplefold-v2"), provider="Apple",
    ),
}
ESMFOLD2_MODELS = frozenset(name for name, spec in MODELS.items() if spec.binary == "cf-ef2")
PROTENIX_MODELS = frozenset(("protenix-v2", "protenix-mini"))
MODEL_ALIASES = {alias: name for name, spec in MODELS.items() for alias in spec.aliases}


def model_name(value: str) -> str:
    key = value.lower()
    return MODEL_ALIASES.get(key, key)


def selected_models(models):
    names = tuple(dict.fromkeys(map(model_name, models)))
    return tuple(MODELS) if "all" in names else names


# Paths relative to --result-dir and filenames shared by writers and readers
RESULT_DIRS = {"msa": "msa", "trim": "trim", "infer": "infer", "score": "score"}
BENCH_DEFAULT_MODEL = "af2m"
BENCH_BATCH_SIZE = 16
SEED_BATCH_SIZE = 8
SCORE_WORKERS = 4
BENCH_STRUCTURE_SUFFIXES = (".cif", ".mmcif", ".pdb")
BENCH_CASES_DIR = "cases"
BENCH_NATIVE_FILENAME = "native.cif"
BENCH_FASTA_FILENAME = "sequences.fa"
BENCH_CHAINS_FASTA = "chains.fa"
BENCH_RESULTS_FILENAME = "bench.tsv"
BENCH_SUMMARY_FILENAME = "bench_summary.tsv"
BENCH_INTERFACES_FILENAME = "bench_interfaces.tsv"
DISOPRED_HOME_ENV = "DISOPRED_HOME"
DISOPRED_FPR = 5
DISOPRED_PROFILE_ROWS = 1024
TRIM_MANIFEST = "trim.json"
STAGE_LOG_PATTERN = "{stage}.log"
INPUTS_FILENAME = "inputs.json"
LEGACY_MSA_INPUT = "query_target.fasta"
MSA_SERVER_A3M_FILENAME = "0.a3m"
MSA_DATABASE_FILES = ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m")
A3M_FILENAME = MSA_SERVER_A3M_FILENAME
MSA_INDEX_FILENAME = "hash_dir_map.tsv"
MSA_WORK_PREFIX = ".msa-work-"
PREDICTION_WORK_PREFIX = ".colabfold-"
PREDICTION_FILENAME = "prediction.json"
SEEDED_PREDICTION_PATTERN = "{model}_seed-{seed}"
STRUCTURE_STEM = "fold"
STRUCTURE_CIF = f"{STRUCTURE_STEM}.cif"
CONTACT_FILENAME = "contacts.npy"
CONFIDENCE_FILENAME = f"{STRUCTURE_STEM}_confidences.json"
CONFIDENCE_SUMMARY_FILENAME = f"{STRUCTURE_STEM}_summary_confidences.json"
SUMMARY_FILENAME = "summary.tsv"
TASKS_FILENAME = "tasks.tsv"
SCORES_FILENAME = "scores.csv"
LEGACY_SCORES_FILENAME = "boltz_results_with_ipsae.csv"
SCORE_REPORT_PATTERN = "{structure}_{pae}_{distance}"
SCORE_PAE_CUTOFF = 10
SCORE_DISTANCE_CUTOFF = 10


# Standalone Python ESMFold2 commands and their Boltz-compatible output layout
ESMFOLD2_REQUIREMENT = "esm==3.4.1.post1"
ESMFOLD2_PYTHON_VERSION = (3, 12)
ESMFOLD2_PYTHON_MODEL = MODELS["esmfold2"].python_model
# Use the released standalone trunks for the two 2.0 variants. Newer Hub revisions
# bundle another copy of ESM-C and use different parameter names.
ESM_PYTHON_REVISIONS = {
    "biohub/ESMFold2": "8fc3ff471022fdce52c77030685eb775de0c00a3",
    "biohub/ESMFold2-Fast": "c6c7958d63f5f2f1f0fed0bb9462316f8ccceea6",
}
ESMFOLD2_DEVICE = "cuda"
ESMFOLD2_PRECISION = "bf16"
ESMFOLD2_MAX_MSA_SEQUENCES = 1000
ESMFOLD2_LOOPS = 20
ESMFOLD2_SAMPLING_STEPS = 200
ESMFOLD2_DIFFUSION_SAMPLES = 1
ESMFOLD2_LM_DROPOUT = 0.0
EMBED_CACHE_SUFFIX = ".pt"
BOLTZ_STRUCTURE_PATTERN = "{name}.cif"
BOLTZ_PAE_PATTERN = "pae_{name}.npz"
BOLTZ_PLDDT_PATTERN = "plddt_{name}.npz"
BOLTZ_CONFIDENCE_PATTERN = "confidence_{name}.json"

# Score plots
PLOT_GROUP_SIZE = 20
PLOT_DPI = 300
PLOT_PALETTE = "Set3"
PLOT_XLABEL = "Data Index Range"
PLOT_SIZE_CM = (8.5, 6)
