import argparse
import json
import subprocess
import sys
from pathlib import Path

from tqdm import tqdm
import pandas as pd
from pandas.errors import EmptyDataError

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
    return res


def read_result(path: Path):
    confidences = path / "fold_confidences.json"
    if confidences.is_file():
        return {path.name: {
            "pae": confidences,
            "json": path / "fold_summary_confidences.json",
            "cif": path / "fold.cif",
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
    return output_path / "boltz_results_with_ipsae.csv"


def build_ipsae_txt_path(structure_file: Path, pae_cutoff: float, dist_cutoff: float) -> Path:
    pae_string = f"{int(pae_cutoff):02d}"
    dist_string = f"{int(dist_cutoff):02d}"
    return structure_file.parent / f"{structure_file.stem}_{pae_string}_{dist_string}.txt"


def run_ipsae(
    pae_file: Path, structure_file: Path, pae_cutoff: float, dist_cutoff: float,
    details_dir: Path | None = None,
) -> Path:
    output_txt = build_ipsae_txt_path(structure_file, pae_cutoff, dist_cutoff)
    if details_dir is not None:
        details_dir.mkdir(parents=True, exist_ok=True)
        output_txt = details_dir / output_txt.name
    if has_valid_ipsae_output(output_txt):
        return output_txt
    if output_txt.exists():
        output_txt.unlink()

    cmd = [
        sys.executable,
        str(ipsae_path),
        str(pae_file),
        str(structure_file),
        str(pae_cutoff),
        str(dist_cutoff),
    ]
    if details_dir is not None:
        cmd.append(str(output_txt.with_suffix("")))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        if output_txt.exists():
            output_txt.unlink()
        raise RuntimeError(
            f"ipsae failed for {structure_file.name}: {result.stderr.strip() or result.stdout.strip()}"
        )
    if not has_valid_ipsae_output(output_txt):
        raise FileNotFoundError(f"Expected ipSAE output not found: {output_txt}")
    return output_txt


def calc_ipsae(
    boltz_predres_out: str,
    output_dir: str,
    pae_cutoff: float = 10,
    dist_cutoff: float = 10,
    details_dir: Path | None = None,
):
    input_root = Path(boltz_predres_out)
    if not input_root.exists():
        raise FileNotFoundError(f"Input path not found: {input_root}")

    result_dirs = [path for path in sorted(input_root.iterdir())
                   if path.is_dir() and not path.name.startswith(".colabfold-")]
    results = [read_result(path) for path in result_dirs]

    json_res = {}
    for result in results:
        for key, files in result.items():
            if "json" in files:
                json_res[key] = read_json(files["json"])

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

    output_csv = resolve_output_csv(Path(output_dir))
    data.to_csv(output_csv)
    print(f"Wrote {len(data)} score rows to {output_csv}")
    return data


def main():
    parser = argparse.ArgumentParser(
        description="扫描推理输出并汇总 ipSAE、pDockQ2、iLIS 和 reactifpTM 等界面评分"
    )
    parser.add_argument("-i", "--input", required=True,
                        help="推理输出根目录，每个子目录包含结构和置信度文件")
    parser.add_argument("-o", "--output", required=True,
                        help="输出 CSV 路径，或目录（目录则写入 boltz_results_with_ipsae.csv）")
    parser.add_argument("--pae-cutoff", type=float, default=10,
                        help="ipSAE 计算的 PAE 阈值 (默认: 10)")
    parser.add_argument("--dist-cutoff", type=float, default=10,
                        help="ipSAE 计算的距离阈值 Å (默认: 10)")
    parser.add_argument("--details-dir", type=Path, help="Directory for per-model scoring reports")
    parser.add_argument("--strict", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    scores = calc_ipsae(args.input, args.output, args.pae_cutoff, args.dist_cutoff, args.details_dir)
    if args.strict and scores.empty:
        print("score: no predictions to score", file=sys.stderr)
        return 1
    if args.strict and scores["ipsae"].isna().any():
        for name, error in scores.loc[scores["ipsae"].isna(), "ipsae_error"].items():
            print(f"score: {name}: {error if pd.notna(error) else 'missing score'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
