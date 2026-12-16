import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory


if __package__:
    from . import cli_options as cli, config
    from .utils import file_sha256, score_sidecars, scoring_environment
    from .prediction_io import artifact_digests
    from .run_report import EVENT_PREFIX
    from .workflow import add_output_arguments, run_individual_stage
else:
    import cli_options as cli
    import config
    from utils import file_sha256, score_sidecars, scoring_environment
    from prediction_io import artifact_digests
    from run_report import EVENT_PREFIX
    from workflow import add_output_arguments, run_individual_stage

ipsae_path = Path(__file__).resolve().parent / "ipsae.py"
SCORE_COLUMNS = {
    "ipSAE": "ipsae",
    "pDockQ": "pdockq",
    "pDockQ2": "pdockq2",
    "LIS": "lis",
    "cLIS": "clis",
    "iLIS": "ilis",
    "reactifpTM": "reactifptm",
}


def read_boltz_result(file: Path):
    res = {file.name: {}}
    for f in file.iterdir():
        if f.name.endswith(".json"):
            res[file.name]["json"] = f
        elif f.name.endswith(".pdb"):
            res[file.name]["pdb"] = f
        elif f.name.endswith(".cif"):
            res[file.name]["cif"] = f
        elif f.name.endswith(".npz") and "pae" in f.name:
            res[file.name]["pae"] = f
        elif f.name.endswith(".npz") and "plddt" in f.name:
            res[file.name]["plddt"] = f
    names = {
        "cif": config.BOLTZ_STRUCTURE_PATTERN,
        "pae": config.BOLTZ_PAE_PATTERN,
        "plddt": config.BOLTZ_PLDDT_PATTERN,
        "json": config.BOLTZ_CONFIDENCE_PATTERN,
    }
    for key, pattern in names.items():
        path = file / pattern.format(name=file.name)
        if path.is_file():
            res[file.name][key] = path
    return res


def read_result(path: Path):
    confidences = path / config.CONFIDENCE_FILENAME
    if confidences.is_file() or (path / config.PREDICTION_FILENAME).is_file():
        return {path.name: {
            "pae": confidences,
            "json": path / config.CONFIDENCE_SUMMARY_FILENAME,
            "cif": path / config.STRUCTURE_CIF,
        }}
    return read_boltz_result(path)


def read_json(file: Path):
    with open(file, "r") as f:
        return json.load(f)


def read_ipsae(file: Path):
    # Only the first max row is used. Model paths in the last field may contain spaces.
    with file.open(encoding="utf-8") as stream:
        header = next((line.split() for line in stream if line.strip()), [])
        columns = {key: header.index(key) for key in ("Type", *SCORE_COLUMNS)}
        for line in stream:
            fields = line.split()
            if fields and fields[columns["Type"]] == "max":
                return {label: float(fields[columns[key]]) for key, label in SCORE_COLUMNS.items()}
    raise ValueError(f"No chain-pair summary in {file}")


def cached_scores(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        scores = read_ipsae(path)
        if math.isfinite(float(scores["ipsae"])):
            return scores
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    return None


def resolve_output_csv(output_path: Path) -> Path:
    if output_path.suffix.lower() == ".csv":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path / config.LEGACY_SCORES_FILENAME


def build_ipsae_txt_path(structure_file: Path, pae_cutoff: float, dist_cutoff: float) -> Path:
    pae_string, dist_string = [f"{int(cutoff):02d}" if int(cutoff) == cutoff else str(cutoff)
                               for cutoff in (pae_cutoff, dist_cutoff)]
    stem = config.SCORE_REPORT_PATTERN.format(structure=structure_file.stem, pae=pae_string, distance=dist_string)
    return structure_file.parent / f"{stem}.txt"


def run_ipsae(
    pae_file: Path, structure_file: Path, pae_cutoff: float, dist_cutoff: float,
    details_dir: Path | None = None,
) -> Path:
    path, _ = score_prediction(pae_file, structure_file, pae_cutoff, dist_cutoff, details_dir, file_sha256(ipsae_path))
    return path


def score_prediction(pae_file: Path, structure_file: Path, pae_cutoff: float, dist_cutoff: float,
                     details_dir: Path | None, scorer_digest: str, *,
                     verified: dict[Path, str] | None = None) -> tuple[Path, dict]:
    def digest(path):
        if verified is not None and path in verified:
            return verified[path]
        return file_sha256(path)

    output_txt = build_ipsae_txt_path(structure_file, pae_cutoff, dist_cutoff)
    if details_dir is not None:
        details_dir.mkdir(parents=True, exist_ok=True)
        output_txt = details_dir / output_txt.name
    cache_file = output_txt.with_suffix(".cache-key")
    cache_key = "\n".join([
        str(float(pae_cutoff)), str(float(dist_cutoff)),
        digest(structure_file), digest(pae_file), scorer_digest,
        *(digest(path) if path is not None and path.is_file() else "-"
          for path in score_sidecars(pae_file)),
    ])
    details = (output_txt.with_suffix(".pml"), output_txt.with_name(output_txt.stem + "_byres.txt"))
    if (cache_file.is_file() and output_txt.is_file()
            and cache_file.read_bytes() == (cache_key + "\n" + file_sha256(output_txt)).encode()
            and all(path.is_file() and path.stat().st_size for path in details)):
        scores = cached_scores(output_txt)
        if scores is not None:
            return output_txt, scores

    with TemporaryDirectory(prefix=".score-", dir=output_txt.parent) as temporary:
        staged = Path(temporary) / output_txt.name
        command = [sys.executable, str(ipsae_path), str(pae_file), str(structure_file),
                   str(pae_cutoff), str(dist_cutoff), str(staged.with_suffix(""))]
        result = subprocess.run(command, capture_output=True, text=True, env=scoring_environment())
        if result.returncode != 0:
            raise RuntimeError(f"ipsae failed for {structure_file.name}: {result.stderr.strip() or result.stdout.strip()}")
        scores = cached_scores(staged)
        if scores is None:
            raise FileNotFoundError(f"Expected ipSAE output not found: {output_txt}")
        cache_file.unlink(missing_ok=True)
        for report in staged.parent.iterdir():
            report.replace(output_txt.parent / report.name)
        staged_key = staged.parent / cache_file.name
        staged_key.write_text(cache_key + "\n" + file_sha256(output_txt), encoding="utf-8")
        staged_key.replace(cache_file)
    return output_txt, scores


def score_sample(path, pae_cutoff, dist_cutoff, details_dir, scorer_digest):
    """Each worker writes only its own staged reports. CSV publication stays in the caller."""
    summary = None
    verified = None
    try:
        files = read_result(path)[path.name]
        if not files:
            return None, None, None
        if "json" in files:
            raw = read_json(files["json"])
            if not isinstance(raw, dict):
                raise ValueError(f"Invalid confidence summary: {files['json']}")
            manifest = path / config.PREDICTION_FILENAME
            if files["json"].name == config.CONFIDENCE_SUMMARY_FILENAME and manifest.is_file():
                prediction = read_json(manifest)
                if "artifacts" in prediction:
                    digests = artifact_digests(path)
                    if digests != prediction["artifacts"]:
                        raise ValueError(f"Prediction artifact checksum mismatch in {path}")
                    # Reuse only this call's freshly verified bytes for the cache key.
                    verified = {path / name: digest for name, digest in digests.items()}
                if "parameters" in prediction:
                    raw.update(model=prediction["model"], seed=prediction["parameters"]["seed"])
            summary = raw
        structure = files.get("pdb") or files.get("cif")
        if structure is None or "pae" not in files:
            raise ValueError("Missing structure or PAE input")
        sample_details = details_dir / path.name if details_dir is not None else None
        _, scores = score_prediction(files["pae"], structure, pae_cutoff, dist_cutoff, sample_details,
                                     scorer_digest, verified=verified)
        return summary, scores, None
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, IndexError) as exc:
        return summary, None, str(exc)


class ScorePool:
    """Start independent score processes as soon as the inference stage publishes each directory."""

    def __init__(self, workers, pae_cutoff, dist_cutoff, details_dir):
        self.options = (pae_cutoff, dist_cutoff, details_dir, file_sha256(ipsae_path))
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.pending = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *args):
        self.executor.shutdown(wait=True, cancel_futures=exc_type is not None)

    def submit(self, path):
        if path not in self.pending:
            self.pending[path] = self.executor.submit(score_sample, path, *self.options)
        return self.pending[path]


def calc_ipsae(
    boltz_predres_out: str,
    output_dir: str,
    pae_cutoff: float = config.SCORE_PAE_CUTOFF,
    dist_cutoff: float = config.SCORE_DISTANCE_CUTOFF,
    details_dir: Path | None = None,
    *, workers: int = config.SCORE_WORKERS, pool: ScorePool | None = None, emit=print,
):
    input_root = Path(boltz_predres_out)
    if not input_root.exists():
        raise FileNotFoundError(f"Input path not found: {input_root}")

    result_dirs = [path for path in sorted(input_root.iterdir())
                   if path.is_dir() and not path.name.startswith(config.PREDICTION_WORK_PREFIX)]
    summaries = {}
    scores_by_sample = {}
    failed_samples = {}
    manager = nullcontext(pool) if pool is not None else ScorePool(workers, pae_cutoff, dist_cutoff, details_dir)
    with manager as scoring:
        # Include historical predictions in the CSV and reuse work already submitted by run.
        for path in result_dirs:
            scoring.submit(path)
        import pandas as pd
        from tqdm import tqdm

        for path in tqdm(result_dirs, "Calculating ipsae", disable=emit is not print):
            summary, scores, error = scoring.pending.pop(path).result()
            if summary is not None:
                summaries[path.name] = summary
            if scores is not None:
                scores_by_sample[path.name] = scores
            if error is not None:
                failed_samples[path.name] = error

    data = pd.DataFrame(summaries).T
    scores = pd.DataFrame.from_dict(scores_by_sample, orient="index", columns=list(SCORE_COLUMNS.values()))
    data = data.reindex(data.index.union(scores.index).union(failed_samples))
    for name in scores:
        data[name] = scores[name]
    data["pdcokq"] = data["pdockq"]  # Legacy CSV column name.
    data["ipsae_error"] = data.index.map(failed_samples)
    data["pae_cutoff"] = pae_cutoff
    data["dist_cutoff"] = dist_cutoff

    output_csv = resolve_output_csv(Path(output_dir))
    with TemporaryDirectory(prefix=".scores-", dir=output_csv.parent) as temporary:
        staged = Path(temporary) / output_csv.name
        data.to_csv(staged)
        staged.replace(output_csv)
    emit(f"Wrote {len(data)} score rows to {output_csv}")
    return data


def main(argv=None, *, pool=None, emit=print, requested=None):
    def error(message):
        if emit is print:
            print(message, file=sys.stderr)
        else:
            emit(message)

    parser = argparse.ArgumentParser(
        prog="structppi score",
        description="扫描推理输出并汇总 ipSAE、pDockQ2、iLIS 和 reactifpTM 等界面评分"
    )
    parser.add_argument("-i", "--input",
                        help="推理输出根目录，每个子目录包含结构和置信度文件")
    add_output_arguments(parser, f"输出 CSV 路径，或目录（目录则写入 {config.LEGACY_SCORES_FILENAME}）")
    parser.add_argument("--details-dir", type=Path, help="Directory for per-model scoring reports")
    parser.add_argument("--strict", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report-events", action="store_true", help=argparse.SUPPRESS)
    cli.add_scoring(parser)
    args = parser.parse_args(argv)
    if args.result_dir is not None:
        return run_individual_stage("score", sys.argv[1:] if argv is None else argv)
    if args.input is None:
        parser.error("-i/--input is required with -o/--output")
    try:
        scores = calc_ipsae(args.input, args.output, args.pae_cutoff, args.dist_cutoff, args.details_dir,
                            workers=args.score_workers, pool=pool, emit=emit)
    except (OSError, ValueError) as exc:
        error(f"score: {exc}")
        return 1
    if args.report_events:
        fields = ["ipsae", "ipsae_error", "pae_cutoff", "dist_cutoff"]
        reported = scores[fields].astype("string").fillna("").to_dict(orient="index")
        emit(EVENT_PREFIX + json.dumps({"scores": reported}))
    if requested is not None:
        historical = scores.loc[~scores.index.isin(requested) & scores["ipsae"].isna()]
        for name, reason in historical["ipsae_error"].items():
            emit(f"Warning: historical prediction {name}: {reason}")
        scores = scores.reindex(list(requested))
    if scores.empty:
        error("score: no predictions to score")
        return 1
    if scores["ipsae"].isna().any():
        for name, reason in scores.loc[scores["ipsae"].isna(), "ipsae_error"].fillna("missing score").items():
            error(f"score: {name}: {reason}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
