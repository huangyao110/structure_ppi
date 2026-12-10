import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tqdm import tqdm
import pandas as pd
from pandas.errors import EmptyDataError

if __package__:
    from . import config
    from .utils import file_sha256
    from .workflow import add_output_arguments, nonnegative_float, run_individual_stage
else:
    import config
    from utils import file_sha256
    from workflow import add_output_arguments, nonnegative_float, run_individual_stage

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
    if confidences.is_file():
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
    # The final Model field can contain an unquoted path with spaces.
    rows = pd.read_csv(file, sep=r"\s+", skiprows=1, usecols=["Type", *SCORE_COLUMNS], index_col=False)
    pair = rows.loc[rows["Type"] == "max", list(SCORE_COLUMNS)].iloc[0]
    return pair.rename(index=SCORE_COLUMNS).to_dict()


def has_valid_ipsae_output(file: Path) -> bool:
    if not file.exists() or file.stat().st_size == 0:
        return False
    try:
        read_ipsae(file)
    except (EmptyDataError, KeyError, IndexError, ValueError):
        return False
    return True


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
    output_txt = build_ipsae_txt_path(structure_file, pae_cutoff, dist_cutoff)
    if details_dir is not None:
        details_dir.mkdir(parents=True, exist_ok=True)
        output_txt = details_dir / output_txt.name
    cache_file = output_txt.with_suffix(".cache-key")
    cache_key = "\n".join([
        str(pae_cutoff), str(dist_cutoff),
        *(file_sha256(path) for path in (structure_file, pae_file, ipsae_path)),
    ])
    if cache_file.is_file() and cache_file.read_text(encoding="utf-8") == cache_key and has_valid_ipsae_output(output_txt):
        return output_txt

    with TemporaryDirectory(prefix=".score-", dir=output_txt.parent) as temporary:
        staged = Path(temporary) / output_txt.name
        command = [sys.executable, str(ipsae_path), str(pae_file), str(structure_file),
                   str(pae_cutoff), str(dist_cutoff), str(staged.with_suffix(""))]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ipsae failed for {structure_file.name}: {result.stderr.strip() or result.stdout.strip()}")
        if not has_valid_ipsae_output(staged):
            raise FileNotFoundError(f"Expected ipSAE output not found: {output_txt}")
        cache_file.unlink(missing_ok=True)
        for report in staged.parent.iterdir():
            report.replace(output_txt.parent / report.name)
        staged_key = staged.parent / cache_file.name
        staged_key.write_text(cache_key, encoding="utf-8")
        staged_key.replace(cache_file)
    return output_txt


def calc_ipsae(
    boltz_predres_out: str,
    output_dir: str,
    pae_cutoff: float = config.SCORE_PAE_CUTOFF,
    dist_cutoff: float = config.SCORE_DISTANCE_CUTOFF,
    details_dir: Path | None = None,
):
    input_root = Path(boltz_predres_out)
    if not input_root.exists():
        raise FileNotFoundError(f"Input path not found: {input_root}")

    result_dirs = [path for path in sorted(input_root.iterdir())
                   if path.is_dir() and not path.name.startswith(config.PREDICTION_WORK_PREFIX)]
    results = [read_result(path) for path in result_dirs]

    json_res = {}
    for result in results:
        for key, files in result.items():
            if "json" in files:
                summary = read_json(files["json"])
                manifest = input_root / key / config.PREDICTION_FILENAME
                if files["json"].name == config.CONFIDENCE_SUMMARY_FILENAME and manifest.is_file():
                    prediction = read_json(manifest)
                    if "parameters" in prediction:
                        summary["model"] = prediction["model"]
                        summary["seed"] = prediction["parameters"]["seed"]
                json_res[key] = summary

    data = pd.DataFrame(json_res).T if json_res else pd.DataFrame()
    scores_by_sample = {}
    failed_samples = {}

    for result in tqdm(results, 'Calculating ipsae'):
        for file_name, file_dct in result.items():
            if "pae" not in file_dct:
                continue
            structure_file = file_dct.get("pdb") or file_dct.get("cif")
            if structure_file is None:
                continue
            try:
                sample_details = details_dir / file_name if details_dir is not None else None
                ipsae_file = run_ipsae(file_dct["pae"], structure_file, pae_cutoff, dist_cutoff, sample_details)
                scores_by_sample[file_name] = read_ipsae(ipsae_file)
            except Exception as exc:
                failed_samples[file_name] = str(exc)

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
    print(f"Wrote {len(data)} score rows to {output_csv}")
    return data


def main():
    parser = argparse.ArgumentParser(
        prog="main.py score",
        description="扫描推理输出并汇总 ipSAE、pDockQ2、iLIS 和 reactifpTM 等界面评分"
    )
    parser.add_argument("-i", "--input",
                        help="推理输出根目录，每个子目录包含结构和置信度文件")
    add_output_arguments(parser, f"输出 CSV 路径，或目录（目录则写入 {config.LEGACY_SCORES_FILENAME}）")
    parser.add_argument("--pae-cutoff", type=nonnegative_float, default=config.SCORE_PAE_CUTOFF,
                        help="ipSAE 计算的 PAE 阈值 (默认: %(default)s)")
    parser.add_argument("--dist-cutoff", type=nonnegative_float, default=config.SCORE_DISTANCE_CUTOFF,
                        help="ipSAE 计算的距离阈值 Å (默认: %(default)s)")
    parser.add_argument("--details-dir", type=Path, help="Directory for per-model scoring reports")
    parser.add_argument("--strict", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.result_dir is not None:
        return run_individual_stage("score", sys.argv[1:])
    if args.input is None:
        parser.error("-i/--input is required with -o/--output")
    try:
        scores = calc_ipsae(args.input, args.output, args.pae_cutoff, args.dist_cutoff, args.details_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"score: {exc}\n")
    if scores.empty:
        print("score: no predictions to score", file=sys.stderr)
        return 1
    if scores["ipsae"].isna().any():
        for name, error in scores.loc[scores["ipsae"].isna(), "ipsae_error"].items():
            print(f"score: {name}: {error if pd.notna(error) else 'missing score'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
