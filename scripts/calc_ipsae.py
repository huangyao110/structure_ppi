import argparse
import json
import subprocess
import sys
from pathlib import Path

from tqdm import tqdm
import pandas as pd
from pandas.errors import EmptyDataError

ipsae_path = Path(__file__).resolve().parent / "ipsae.py"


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
        elif f.name.endswith(".txt") and "_byres" not in f.name:
            res[file.name]["ipsae"] = f
    return res


def read_json(file: Path):
    with open(file, "r") as f:
        return json.load(f)


def read_ipsae(file: Path):
    d = pd.read_csv(file, sep=r"\s+", skiprows=1)
    max_row = d[d["Type"] == "max"].iloc[0]
    return max_row["ipSAE"], max_row["pDockQ"]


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


def run_ipsae(pae_file: Path, structure_file: Path, pae_cutoff: float, dist_cutoff: float) -> Path:
    output_txt = build_ipsae_txt_path(structure_file, pae_cutoff, dist_cutoff)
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
):
    input_root = Path(boltz_predres_out)
    if not input_root.exists():
        raise FileNotFoundError(f"Input path not found: {input_root}")

    boltz_out_files = [file for file in input_root.iterdir() if file.is_dir()]
    boltz_results = [read_boltz_result(file) for file in boltz_out_files]

    json_res = {}
    for result in boltz_results:
        for key, files in result.items():
            if "json" in files:
                json_res[key] = read_json(files["json"])

    data = pd.DataFrame(json_res).T if json_res else pd.DataFrame()
    ipsae_vs = {}
    pdockq_vs = {}
    failed_samples = {}

    for result in tqdm(boltz_results, 'Calculating ipsae'):
        for file_name, file_dct in result.items():
            if "pae" not in file_dct:
                continue
            structure_file = file_dct.get("pdb") or file_dct.get("cif")
            if structure_file is None:
                continue
            try:
                ipsae_file = file_dct.get("ipsae")
                if ipsae_file is None or not has_valid_ipsae_output(ipsae_file):
                    ipsae_file = run_ipsae(file_dct["pae"], structure_file, pae_cutoff, dist_cutoff)
                ipsae_score, pdockq_score = read_ipsae(ipsae_file)
                ipsae_vs[file_name] = ipsae_score
                pdockq_vs[file_name] = pdockq_score
            except Exception as exc:
                failed_samples[file_name] = str(exc)

    if data.empty:
        data = pd.DataFrame(index=sorted(set(ipsae_vs) | set(pdockq_vs)))

    data["ipsae"] = data.index.map(ipsae_vs)
    data["pdcokq"] = data.index.map(pdockq_vs)
    data["ipsae_error"] = data.index.map(failed_samples)

    output_csv = resolve_output_csv(Path(output_dir))
    data.to_csv(output_csv)
    return data


def main():
    parser = argparse.ArgumentParser(
        description="扫描 Boltz 输出目录，计算 ipSAE/pDockQ 并汇总到 CSV"
    )
    parser.add_argument("-i", "--input", required=True,
                        help="Boltz 推理输出根目录（每个子目录为一个复合物，含 .cif/.pdb/.npz/.json）")
    parser.add_argument("-o", "--output", required=True,
                        help="输出 CSV 路径，或目录（目录则写入 boltz_results_with_ipsae.csv）")
    parser.add_argument("--pae-cutoff", type=float, default=10,
                        help="ipSAE 计算的 PAE 阈值 (默认: 10)")
    parser.add_argument("--dist-cutoff", type=float, default=10,
                        help="ipSAE 计算的距离阈值 Å (默认: 10)")
    args = parser.parse_args()
    calc_ipsae(args.input, args.output, pae_cutoff=args.pae_cutoff, dist_cutoff=args.dist_cutoff)


if __name__ == "__main__":
    main()
