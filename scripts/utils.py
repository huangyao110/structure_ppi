"""Shared utilities for structppi_tools scripts."""
import csv
import hashlib
import logging
import json
from tempfile import TemporaryDirectory
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

if __package__:
    from . import config
else:
    import config


def str_hash(s: str, algorithm: str = "md5", salt: str = "") -> str:
    """
    计算字符串hash值

    Args:
        s: 输入字符串（支持中文）
        algorithm: hash算法 ('md5', 'sha1', 'sha256', 'sha512', 'blake2b')
        salt: 可选的盐值

    Returns:
        16进制hash字符串
    """
    if not s and not salt:
        return ""
    text = f"{salt}{s}".encode("utf-8")
    hasher = hashlib.new(algorithm)
    hasher.update(text)
    return hasher.hexdigest()


def md5_str(s: str) -> str:
    return str_hash(s, "md5")


def sha256_str(s: str) -> str:
    return str_hash(s, "sha256")


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def scoring_environment() -> dict[str, str]:
    """Avoid nested thread pools in parallel score processes. Explicit settings win."""
    env = os.environ.copy()
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env.setdefault(variable, "1")
    return env


def score_cutoff(value):
    return f"{int(value):02d}" if int(value) == value else str(value)


def score_report_path(structure_file: Path, pae_cutoff: float, dist_cutoff: float) -> Path:
    stem = config.SCORE_REPORT_PATTERN.format(structure=structure_file.stem, pae=score_cutoff(pae_cutoff),
                                             distance=score_cutoff(dist_cutoff))
    return structure_file.parent / f"{stem}.txt"


def score_sidecars(pae: Path) -> tuple[Path | None, Path | None]:
    """Resolve the optional pLDDT and summary inputs identically for scoring and caching."""
    if "_seed_" in pae.name and pae.name.endswith("_pae.npz"):
        return None, pae.with_name(pae.name.removesuffix("_pae.npz") + "_confidences.json")
    if pae.suffix == ".npz" and "pae" in pae.name:
        return (pae.with_name(pae.name.replace("pae", "plddt", 1)),
                pae.with_name(pae.name.replace("pae", "confidence", 1)).with_suffix(".json"))
    for part in ("confidences", "full_data"):
        if part in pae.name:
            return None, pae.with_name(pae.name.replace(part, "summary_confidences", 1))
    return None, None


def setup_logging(level: int = logging.INFO) -> None:
    """配置日志，支持多进程"""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(processName)s - %(levelname)s - %(message)s",
        force=True,
    )


_SEQUENCE_SPACES = str.maketrans("", "", " \t\r\n")


def fasta_entries(lines: Iterable[str], *, a3m=False, full_header=False) -> Iterable[tuple[str, str]]:
    """Read plain FASTA IDs and sequences without constructing SeqRecords on cache hits."""
    title = None
    parts = []
    for line in lines:
        if line.startswith(">"):
            if title is not None:
                yield title, "".join(parts)
            title = line[1:].strip()
            if title and not full_header:
                title = title.split(None, 1)[0]
            parts = []
        elif title is None:
            if a3m and (not line.strip() or line.startswith("#")):
                continue
            raise ValueError("Expected a FASTA header before the first sequence")
        else:
            parts.append(line.translate(_SEQUENCE_SPACES))
    if title is not None:
        yield title, "".join(parts)


def chain_label(index: int) -> str:
    """Convert a zero-based chain index to A … Z, AA … AZ, etc."""
    label = ""
    index += 1
    while index > 0:
        index, letter = divmod(index - 1, 26)
        label = chr(ord("A") + letter) + label
    return label


def protein_sequence(raw: str, source: str) -> str:
    sequence = raw.upper()
    if not raw.isascii() or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYX]+", sequence):
        raise ValueError(f"{source} must contain an ungapped protein sequence (standard residues or X)")
    return sequence


def protein_records(path: Path) -> list[tuple[str, str]]:
    records = []
    with path.open() as stream:
        for name, raw in fasta_entries(stream):
            records.append((name, protein_sequence(raw, f"{path}: record {name!r}")))
    if not records:
        raise ValueError(f"{path} does not contain any FASTA records")
    return records


def read_fasta(path: Path) -> Tuple[List[str], List[str]]:
    """Keep full headers for MSA filenames and diagnostics."""
    headers, sequences = [], []
    with path.open(encoding="utf-8") as stream:
        records = fasta_entries((line.strip() for line in stream if line.strip()), full_header=True)
        for header, sequence in records:
            if not sequence:
                raise ValueError(f"Invalid FASTA records in {path}")
            headers.append(header)
            sequences.append(sequence)
    return headers, sequences


def read_csv_sequences(path: Path) -> Tuple[List[str], List[str]]:
    """读取CSV文件，返回headers和sequences列表"""
    headers: List[str] = []
    seqs: List[str] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return headers, seqs
        field_map = {name.lower().strip(): name for name in reader.fieldnames if name}
        seq_key = field_map.get("sequence") or field_map.get("seq")
        id_key = field_map.get("id") or field_map.get("name") or field_map.get("header")
        if not seq_key:
            raise ValueError(f"CSV缺少sequence列: {path}")
        for i, row in enumerate(reader):
            seq = (row.get(seq_key) or "").strip()
            seq = re.sub(r"\s+", "", seq)
            if not seq:
                continue
            header = (row.get(id_key) or "").strip() if id_key else ""
            if not header:
                header = f"query_{i}"
            headers.append(header)
            seqs.append(seq)
    return headers, seqs


def read_input_sequences(path: Path) -> Tuple[List[str], List[str]]:
    suffix = path.suffix.lower()
    if suffix in {".fasta", ".fa", ".faa"}:
        return read_fasta(path)
    if suffix == ".csv":
        return read_csv_sequences(path)
    raise ValueError(f"不支持的输入格式: {path}")


def build_hash_output_dir(root: Path, digest: str, depth: int) -> Path:
    """根据digest和分片深度构造目录路径，例如 depth=2 时 root/ab/cd/<digest>"""
    if depth <= 0:
        return root / digest
    parts = []
    for i in range(depth):
        chunk = digest[i * 2 : i * 2 + 2]
        if not chunk:
            break
        parts.append(chunk)
    return root.joinpath(*parts, digest)


def safe_id(value: str) -> str:
    """将任意字符串转为仅含字母数字和 _- 的安全标识符"""
    return "".join(c if c.isalnum() or c in "_-" else "_" for c in value)


def write_hash_dir_map(map_file: Path, mapping_rows: Iterable[Tuple[str, str]]) -> None:
    """写入 hash_name -> 相对目录 的TSV映射文件"""
    with open(map_file, "w", encoding="utf-8") as f:
        f.write("hash_name\thash_name_dir\n")
        for digest, rel_dir in mapping_rows:
            f.write(f"{digest}\t{rel_dir}\n")


def read_hash_dir_map(a3m_root: Path, wanted: set[str] | None = None) -> Dict[str, Path]:
    """读取 hash_dir_map.tsv，返回 {hash: 绝对目录} 映射"""
    map_file = a3m_root / config.MSA_INDEX_FILENAME
    mappings: Dict[str, Path] = {}
    if not map_file.exists():
        return mappings
    try:
        with open(map_file, "r", encoding="utf-8") as f:
            f.readline()  # header
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    continue
                seq_hash, rel_dir = parts
                if wanted is not None and seq_hash not in wanted:
                    continue
                abs_dir = (a3m_root / rel_dir).resolve()
                if abs_dir.exists() and abs_dir.is_dir():
                    mappings[seq_hash] = abs_dir
    except Exception as e:
        logging.warning("Error reading %s: %s", map_file, e)
    return mappings


def read_json(path: Path):
    return json.loads(path.read_bytes())


def write_json(path: Path, value) -> None:
    with TemporaryDirectory(prefix=".json-", dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def csv2fasta(csv_f, fasta_f):
    """Append CSV records using the same column conventions as msa."""
    headers, sequences = read_csv_sequences(Path(csv_f))
    with Path(fasta_f).open("a", encoding="utf-8") as output:
        for header, sequence in zip(headers, sequences, strict=True):
            output.write(f">{header}\n{sequence}\n")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="将 CSV 中的序列追加到 FASTA",
                            epilog="示例  python scripts/utils.py -c proteins.csv -f proteins.fa")
    parser.add_argument("-c", "--csv", required=True)
    parser.add_argument("-f", "--fasta", required=True)
    args = parser.parse_args()
    csv2fasta(args.csv, args.fasta)
