import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory


if __package__:
    from . import cli_options as cli, config
    from .utils import file_sha256, read_json, score_report_path, score_sidecars
    from .prediction_io import artifact_digests
    from .run_report import EVENT_PREFIX, write_table
    from .workflow import add_output_arguments, run_individual_stage
else:
    import cli_options as cli
    import config
    from utils import file_sha256, read_json, score_report_path, score_sidecars
    from prediction_io import artifact_digests
    from run_report import EVENT_PREFIX, write_table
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
    "CCC": "ccc",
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


def read_ipsae(file: Path):
    # Only the first max row is used. Model paths in the last field may contain spaces.
    with file.open(encoding="utf-8") as stream:
        header = next((line.split() for line in stream if line.strip()), [])
        columns = {key: header.index(key) for key in ("Type", *SCORE_COLUMNS)}
        for line in stream:
            fields = line.split()
            if fields and fields[columns["Type"]] == "max":
                scores = {label: float(fields[columns[key]]) for key, label in SCORE_COLUMNS.items()}
                if not math.isnan(scores["ccc"]):
                    scores["ccc"] = int(fields[columns["CCC"]])
                return scores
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

    output_txt = score_report_path(structure_file, pae_cutoff, dist_cutoff)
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
        try:
            if __package__:
                from .ipsae import score_structure
            else:
                from ipsae import score_structure
            score_structure(pae_file, structure_file, pae_cutoff, dist_cutoff, staged.with_suffix(""))
        except Exception as exc:
            # Isolate malformed external inputs to the current sample, including
            # compressed archive errors. Never swallow process cancellation.
            raise RuntimeError(f"ipsae failed for {structure_file.name}: {exc}") from exc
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
                if not isinstance(prediction, dict):
                    raise ValueError(f"Invalid prediction record: {manifest}")
                config.validate_model_checkpoint(prediction.get("model"), prediction.get("checkpoint"))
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
    """Score published predictions in a bounded thread pool shared across cases."""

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


def sample_results(paths, workers, pae, dist, details, pool, *, show_progress):
    """Use the outer case worker directly when it already limits concurrency."""
    if pool is None and (workers == 1 or len(paths) <= 1):
        digest = file_sha256(ipsae_path)
        for path in paths:
            yield path.name, score_sample(path, pae, dist, details, digest)
        return
    manager = nullcontext(pool) if pool is not None else ScorePool(workers, pae, dist, details)
    with manager as scoring:
        # Reuse work submitted while the GPU was running and include historical predictions.
        for path in paths:
            scoring.submit(path)
        if show_progress:
            from tqdm import tqdm
            paths = tqdm(paths, "Calculating ipSAE")
        for path in paths:
            yield path.name, scoring.pending.pop(path).result()


def score_directory(input_root, output, pae_cutoff, dist_cutoff, details, *, workers, pool, emit):
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_root}")
    paths = [p for p in sorted(input_root.iterdir())
             if p.is_dir() and not p.name.startswith(config.PREDICTION_WORK_PREFIX)]
    fields = {}
    rows = {}
    for name, (summary, scores, error) in sample_results(
            paths, workers, pae_cutoff, dist_cutoff, details, pool, show_progress=emit is print):
        if summary is None and scores is None and error is None:
            continue
        row = dict(summary or {})
        fields.update(dict.fromkeys(row))
        row.update(dict.fromkeys(SCORE_COLUMNS.values()))
        row.update(scores or {})
        row.update(pdcokq=row["pdockq"], ipsae_error=error, pae_cutoff=pae_cutoff, dist_cutoff=dist_cutoff)
        rows[name] = row
    fields.update(dict.fromkeys((*SCORE_COLUMNS.values(), "pdcokq", "ipsae_error", "pae_cutoff", "dist_cutoff")))
    output_csv = resolve_output_csv(output)
    write_table(output_csv, ("", *fields), ({**row, "": name} for name, row in rows.items()), delimiter=",")
    emit(f"Wrote {len(rows)} score rows to {output_csv}")
    return rows, list(fields)


def calc_ipsae(
    boltz_predres_out: str,
    output_dir: str,
    pae_cutoff: float = config.SCORE_PAE_CUTOFF,
    dist_cutoff: float = config.SCORE_DISTANCE_CUTOFF,
    details_dir: Path | None = None,
    *, workers: int = config.SCORE_WORKERS, pool: ScorePool | None = None, emit=print,
):
    """Keep the Python API's DataFrame return type without importing pandas for CLI jobs."""
    import pandas as pd

    rows, fields = score_directory(Path(boltz_predres_out), Path(output_dir), pae_cutoff, dist_cutoff, details_dir,
                                   workers=workers, pool=pool, emit=emit)
    return pd.DataFrame.from_dict(rows, orient="index", columns=fields)


def report_scores(rows, report_events, requested, emit, error):
    if report_events:
        fields = ("ipsae", "ipsae_error", "pae_cutoff", "dist_cutoff")
        reported = {name: {key: "" if row[key] is None else str(row[key]) for key in fields}
                    for name, row in rows.items()}
        emit(EVENT_PREFIX + json.dumps({"scores": reported}))
    if requested is not None:
        for name, row in rows.items():
            if name not in requested and row["ipsae"] is None:
                emit(f"Warning: historical prediction {name}: {row['ipsae_error']}")
        rows = {name: rows.get(name, {}) for name in requested}
    if not rows:
        error("score: no predictions to score")
        return 1
    failed = False
    for name, row in rows.items():
        if row.get("ipsae") is None:
            error(f"score: {name}: {row.get('ipsae_error') or 'missing score'}")
            failed = True
    return int(failed)


def main(argv=None, *, pool=None, emit=print, requested=None):
    def error(message):
        if emit is print:
            print(message, file=sys.stderr)
        else:
            emit(message)

    parser = cli.command_parser("score", "汇总 ipSAE、pDockQ2、iLIS、reactifpTM 和 CCC 等界面评分",
                                usage="%(prog)s (--result-dir DIR | -i INPUT -o OUTPUT) [选项]")
    parser.add_argument("-i", "--input",
                        help="推理输出根目录，每个子目录包含结构和置信度文件")
    add_output_arguments(parser, f"输出 CSV 路径，或目录（目录则写入 {config.LEGACY_SCORES_FILENAME}）")
    parser.add_argument("--details-dir", type=Path, help="各模型评分明细的输出目录")
    parser.add_argument("--strict", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report-events", action="store_true", help=argparse.SUPPRESS)
    cli.add_scoring(parser)
    args = parser.parse_args(argv)
    if args.result_dir is not None:
        return run_individual_stage("score", sys.argv[1:] if argv is None else argv)
    if args.input is None:
        parser.error("-i/--input is required with -o/--output")
    try:
        rows, _ = score_directory(Path(args.input), Path(args.output), args.pae_cutoff, args.dist_cutoff,
                                  args.details_dir, workers=args.score_workers, pool=pool, emit=emit)
    except (OSError, ValueError) as exc:
        error(f"score: {exc}")
        return 1
    return report_scores(rows, args.report_events, requested, emit, error)


if __name__ == "__main__":
    raise SystemExit(main())
