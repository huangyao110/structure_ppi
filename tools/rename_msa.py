import argparse
import sys
from pathlib import Path

if __package__ and "." in __package__:
    from ..scripts import config
    from ..scripts.msa_cache import a3m_query, alignment_files
    from ..scripts.utils import build_hash_output_dir, md5_str, write_hash_dir_map
else:
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import config
    from scripts.msa_cache import a3m_query, alignment_files
    from scripts.utils import build_hash_output_dir, md5_str, write_hash_dir_map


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
    query = a3m_query(a3m_path)
    if not query:
        raise ValueError(f"Missing sequence in {a3m_path}")
    return md5_str(query.upper())


def move_root_contents_to_dir(root: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    # A root-level 0.a3m may sit next to other results or unrelated user files.
    for name in (config.A3M_FILENAME, *config.MSA_DATABASE_FILES):
        child = root / name
        if child.is_file():
            child.rename(dst / name)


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
    pairs = {(p.parent, p) for p in alignment_files(root) if p.is_file()}
    return sorted(pairs, key=lambda item: (len(item[0].parts), str(item[0])), reverse=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=f"按 {config.A3M_FILENAME} 首条序列的 MD5 重命名目录",
                                     epilog="示例  structppi rename-msa alignments --dry-run")
    parser.add_argument("root", type=str, help=f"目标目录。仅重命名每个 {config.A3M_FILENAME} 所在父目录")
    parser.add_argument("--dry-run", action="store_true", help="仅打印重命名计划，不实际执行")
    parser.add_argument("--depth", type=int, default=config.MSA_HASH_DEPTH, help="统一分片深度（默认: %(default)s）")
    args = parser.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"无效目录: {root}")

    targets = collect_targets(root)
    if not targets:
        raise SystemExit(f"{root} 下未找到可处理的 {config.A3M_FILENAME}")

    failed = 0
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
            failed += 1
            continue
        mapping_rows.append((digest, str(dst.relative_to(root))))
        if src == dst:
            print(f"[SKIP] {target} 已是目标名称")
            skipped += 1
            continue
        action = "PLAN" if args.dry_run else "DONE"
        print(f"[{action}] {src} -> {dst}")
        renamed += 1

    if not args.dry_run and not failed:
        map_file = root / config.MSA_INDEX_FILENAME
        write_hash_dir_map(map_file, mapping_rows)
        print(f"[TSV] {map_file}")

    print(f"完成: renamed={renamed}, skipped={skipped}, failed={failed}, total={len(targets)}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
