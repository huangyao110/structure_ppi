import argparse
import sys
from pathlib import Path

try:
    from . import config
    from .utils import build_hash_output_dir, md5_str, write_hash_dir_map
except ImportError:
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    import config
    from utils import build_hash_output_dir, md5_str, write_hash_dir_map


def read_query_sequence(a3m_path: Path) -> str:
    lines = a3m_path.read_text(encoding="utf-8").splitlines()
    records: list[tuple[str, str]] = []
    current_header = ""
    current_seq: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_header:
                records.append((current_header, "".join(current_seq).strip()))
            current_header = line[1:].strip().split()[0]
            current_seq = []
            continue
        if current_header:
            current_seq.append(line)
    if current_header:
        records.append((current_header, "".join(current_seq).strip()))

    seq = ""
    for header, candidate in records:
        if header.lower().startswith("query") and candidate:
            seq = candidate
            break
    if not seq and records:
        seq = records[0][1]
    if not seq:
        raise ValueError(f"未在 {a3m_path} 找到query序列")
    return seq


def unique_target_path(dst: Path) -> Path:
    if not dst.exists():
        return dst
    index = 1
    while True:
        candidate = dst.with_name(f"{dst.name}_{index}")
        if not candidate.exists():
            return candidate
        index += 1


def hash_for_a3m(a3m_path: Path) -> str:
    return md5_str(read_query_sequence(a3m_path))


def move_root_contents_to_dir(root: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for child in list(root.iterdir()):
        if child == dst:
            continue
        child.rename(dst / child.name)


def rename_one(
    root: Path,
    dir_path: Path,
    a3m_path: Path,
    dry_run: bool,
    fixed_depth: int
) -> tuple[Path, Path, str]:
    digest = hash_for_a3m(a3m_path)
    src = dir_path
    dst = build_hash_output_dir(root, digest, fixed_depth)
    if src == dst:
        return src, dst, digest
    dst = unique_target_path(dst)
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src == root:
            move_root_contents_to_dir(root, dst)
        else:
            src.rename(dst)
    return src, dst, digest


def collect_targets(root: Path) -> list[tuple[Path, Path]]:
    pairs = {(p.parent, p) for p in root.rglob(config.A3M_FILENAME) if p.is_file()}
    return sorted(pairs, key=lambda item: (len(item[0].parts), str(item[0])), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=f"按 {config.A3M_FILENAME} 首条序列的 MD5 重命名目录")
    parser.add_argument("root", type=str, help=f"目标目录。仅重命名每个 {config.A3M_FILENAME} 所在父目录")
    parser.add_argument("--dry-run", action="store_true", help="仅打印重命名计划，不实际执行")
    parser.add_argument("--depth", type=int, default=config.MSA_HASH_DEPTH, help="统一分片深度（默认: %(default)s）")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"无效目录: {root}")

    targets = collect_targets(root)
    if not targets:
        raise SystemExit(f"{root} 下未找到可处理的 {config.A3M_FILENAME}")

    renamed = 0
    skipped = 0
    mapping_rows: list[tuple[str, str]] = []
    for target, a3m_path in targets:
        try:
            src, dst, digest = rename_one(
                root,
                target,
                a3m_path,
                dry_run=args.dry_run,
                fixed_depth=args.depth
            )
        except Exception as e:
            print(f"[ERROR] {target}: {e}")
            skipped += 1
            continue
        mapping_rows.append((digest, str(dst.relative_to(root))))
        if src == dst:
            print(f"[SKIP] {target} 已是目标名称")
            skipped += 1
            continue
        action = "PLAN" if args.dry_run else "DONE"
        print(f"[{action}] {src} -> {dst}")
        renamed += 1

    if not args.dry_run:
        map_file = root / config.MSA_INDEX_FILENAME
        write_hash_dir_map(map_file, mapping_rows)
        print(f"[TSV] {map_file}")

    print(f"完成: renamed={renamed}, skipped={skipped}, total={len(targets)}")


if __name__ == "__main__":
    main()
