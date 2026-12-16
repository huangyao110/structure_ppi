"""Project defaults, backend sources, and on-disk result layout."""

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
CUDA_REPOSITORY = "https://github.com/sokrypton/colabfold-cuda.git"
CUDA_REVISION = "d136a12e8f5b71f02815318601f29fe069fb5177"
CUDA_TOOLKIT_MIN_VERSION = (12, 1)
CUDA_TOOLKIT_BLACKWELL_MIN_VERSION = (12, 8)
CUDA_TOOLKIT_CONDA_RELEASES = ("12.8.1", "12.6.3", "12.4.1", "12.2.2", "12.1.1")
MANAGED_CUDA_TOOLKITS_DIR = "cuda-toolkit"
CUDA_TOOLKIT_INSTALL_GUIDE = "https://docs.nvidia.com/cuda/cuda-installation-guide-linux/"
WEIGHTS_DIR = Path("~/.cache/localfold")
DOCTOR_DEFAULT_MODEL = "af2"
DOCTOR_RESULTS_DIR = "doctor-results"
DOCTOR_SAMPLE_CHAINS = {"query": "AEKLAEELAKKLAE", "target": "GSVTQANLSTGQVA"}


@dataclass(frozen=True)
class Model:
    version: str
    source: str
    binary: str | None
    checkpoint: str
    output_format: str
    weight_files: tuple[str, ...]
    inference_defaults: dict[str, int]
    backend: str = "colabfold-cuda"
    score_fields: tuple[str, ...] = ()


AF3_BUNDLE = "https://huggingface.co/sokrypton/af3-any-model/tree"
AF3_INFERENCE_DEFAULTS = {"seed": 42, "recycles": 3, "steps": 200, "samples": 1}
RANKING_FIELDS = ("ranking_score", "has_clash", "fraction_disordered")
SIMPLEFOLD2 = "simplefold2"
SF2_REVISION = "68e42288b5b29967f73e1bb71b0d34f06ce602e8"
SF2_PACKAGE = f"simplefold2 @ git+https://github.com/apple-aiml-research/ml-simplefold.git@{SF2_REVISION}"
SF2_VARIANTS = {
    "3b": "simplefold2_3b", "3b-pdbonly": "simplefold2_3b_pdbonly",
    "850m": "simplefold2_850m", "410m": "simplefold2_410m", "155m": "simplefold2_155m",
}


def sf2_checkpoint(value: str) -> str:
    """Short names select Apple releases. Keep explicit local paths case-sensitive."""
    key = value.lower().replace("_", "-").removeprefix("simplefold2-")
    return SF2_VARIANTS.get(key, value)


def checkpoint_name(model, args):
    return args.sf_model if model == SIMPLEFOLD2 else MODELS[model].checkpoint


DEFAULT_SCREEN_MODEL = SIMPLEFOLD2
MODELS = {
    "opendde-v2": Model(
        "OpenDDE 2.0.0 (Aureka)",
        f"{AF3_BUNDLE}/73fab36883c193147799069fe40ce9d3b7eb0b10/opendde",
        "cf-af3", "opendde_v2", "cif", ("af3am-opendde_v2/opendde_v2.int8.bin.zst",),
        {**AF3_INFERENCE_DEFAULTS}, score_fields=RANKING_FIELDS,
    ),
    "mol-1": Model(
        "Mol-1 (Molence Bio)",
        f"{AF3_BUNDLE}/1b41e3337b861081c321420c3f4a40ff9e2a6044/mol1",
        "cf-af3", "mol1", "cif", ("af3am-mol1/mol1.int8.bin.zst",),
        {**AF3_INFERENCE_DEFAULTS}, score_fields=RANKING_FIELDS,
    ),
    "af2": Model(
        "AlphaFold-Multimer v3 (Google DeepMind)",
        "https://huggingface.co/sokrypton/localfold/tree/b61b5a3ed56470025daeac7986f884bb5451d2fd/af2-multimer-int5",
        "cf-af2", "model_1_multimer_v3", "pdb",
        tuple(f"model-multimer/weights-{index:02d}.int5.bin" for index in range(8)) + ("model-multimer/manifest.json",),
        {"seed": 0, "recycles": 3, "max-msa": 512, "max-extra": 1024},
    ),
    "esmfold2": Model(
        "ESMFold2 with ESM-C 6B (Biohub)",
        f"{AF3_BUNDLE}/6527d516857d9006063536809505951e2c30df9f/esmfold2",
        "cf-ef2", "ef2", "pdb",
        ("af3am-esmfold2/esmfold2.bin.zst", "af3am-esmfold2/esmfold2.lm.npz", "af3am-esmc/esmc.bin.zst"),
        {"seed": 0, "passes": 4, "steps": 200},
    ),
    "boltz-2": Model(
        "Boltz-2",
        f"{AF3_BUNDLE}/ba282d31e471ec044458e8653dcbbe22150ff346/boltz2",
        "cf-af3", "boltz2", "cif", ("af3am-boltz2/boltz2.int8.bin.zst",),
        {**AF3_INFERENCE_DEFAULTS}, score_fields=RANKING_FIELDS,
    ),
    SIMPLEFOLD2: Model(
        "SimpleFold2 (Apple)",
        "https://github.com/apple-aiml-research/ml-simplefold",
        None, SF2_VARIANTS["3b"], "cif", (), {"seed": 42}, backend="simplefold2",
        score_fields=RANKING_FIELDS + ("gpde", "complex_iplddt", "complex_ipde"),
    ),
}


def model_name(value: str) -> str:
    key = value.lower()
    return SIMPLEFOLD2 if key in ("simplefoldv2", "simplefold-v2", "sf2") else key


def selected_models(models):
    names = tuple(dict.fromkeys(map(model_name, models)))
    return tuple(MODELS) if "all" in names else names


# Paths relative to --result-dir and filenames shared by writers and readers
RESULT_DIRS = {"msa": "msa", "trim": "trim", "infer": "infer", "score": "score"}
BENCH_DEFAULT_MODEL = "af2"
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
ESMFOLD2_PYTHON_MODEL = "biohub/ESMFold2"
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
