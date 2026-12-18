"""Export external model inputs, using the project's existing alignment cache."""

import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import cli_options as cli
    from .msa_cache import find_cached_alignments
    from .pair_inputs import sequence_pairs
    from .utils import protein_records, safe_id, sha256_str
else:
    import cli_options as cli
    from msa_cache import find_cached_alignments
    from pair_inputs import sequence_pairs
    from utils import protein_records, safe_id, sha256_str


def proteinx_chain(sequence, alignment):
    directory = alignment.parent
    if (directory / alignment.stem).is_dir():
        directory = directory / alignment.stem
    return {"proteinChain": {"sequence": sequence, "count": 1,
                             "msa": {"precomputed_msa_dir": str(directory), "pairing_db": "uniref100"}}}


def short_id(value):
    name = safe_id(value)
    if len(name.encode()) > 95:
        return name[:18] + "_" + sha256_str(value)[:16]
    return name


def write_inputs(pairs, chains, msa_dir, output, fmt):
    # Validate every input before publishing. Both formats refer to the original A3M cache.
    alignments = find_cached_alignments(msa_dir, (seq for _, seq in chains))
    missing = {name for name, seq in chains if seq not in alignments}
    if missing:
        raise ValueError(f"Missing MSA for {len(missing)} record(s): {', '.join(sorted(missing)[:5])}")
    if fmt == "proteinx" and output.resolve() in {p.resolve() for p in alignments.values()}:
        raise ValueError("Output would overwrite an alignment")
    directory = output.parent if fmt == "proteinx" else output
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        if fmt == "proteinx":
            with (stage / output.name).open("w", encoding="utf-8") as stream:
                stream.write("[")
                for i, pair in enumerate(pairs):
                    (q, _), (t, _) = pair
                    entry = dict(name=f"{q}_{t}", sequences=[proteinx_chain(seq, alignments[seq]) for _, seq in pair])
                    if i:
                        stream.write(",")
                    stream.write("\n    " + json.dumps(entry, indent=4, ensure_ascii=False).replace("\n", "\n    "))
                stream.write("\n]")
        else:
            for i, pair in enumerate(pairs, 1):
                (q, _), (t, _) = pair
                name = f"complex_{i:04d}_{short_id(q)}_{short_id(t)}.fasta"
                (stage / name).write_text("".join(
                    f">{role}|protein|{alignments[seq]}\n{seq}\n" for role, (_, seq) in zip("QT", pair, strict=True)))
        for path in stage.iterdir():
            path.replace(directory / path.name)


def main(argv=None):
    parser = cli.command_parser("export", "按指定配对或全组合导出 ProteinX 或 Boltz 输入")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("-q", "--query", type=Path, help="对 query 和 target FASTA 做全组合")
    mode.add_argument("-i", "--input", "-p", "--pairs", dest="pairs", type=Path, help="只导出表中配对，可用两列或附加 0/1 标签")
    parser.add_argument("-t", "--target", type=Path)
    parser.add_argument("-f", "--fasta", "--fasta-dir", "--fasta_dir", type=Path, help="将配对表中的 ID 映射到序列")
    parser.add_argument("--msa-dir", "-a3m", "--a3m-dir", "--a3m_dir", type=Path, required=True)
    parser.add_argument("--format", choices=("proteinx", "boltz"), default="proteinx")
    parser.add_argument("-o", "--output", type=Path, required=True, help="ProteinX JSON 文件或 Boltz FASTA 输出目录")
    args = parser.parse_args(argv)
    if bool(args.query) != bool(args.target) or (args.fasta and not args.pairs):
        parser.error("Use -q QUERY -t TARGET or --pairs TABLE [--fasta FILE_OR_DIR]")
    try:
        output = args.output.expanduser().absolute()
        msa = args.msa_dir.expanduser().resolve()
        if not msa.is_dir():
            raise ValueError(f"MSA directory does not exist: {msa}")
        sources = [path.expanduser().resolve() for path in (args.query, args.target, args.pairs, args.fasta) if path]
        if output.is_symlink() or output.resolve() in sources:
            raise ValueError("Choose an output distinct from the input files")
        if args.pairs:
            pairs = [tuple(zip(fields[:2], seqs, strict=True)) for fields, seqs in
                     sequence_pairs(args.pairs.expanduser(), args.fasta, optional_label=True)]
            chains = {chain for pair in pairs for chain in pair}
            count = len(pairs)
        else:
            queries = protein_records(args.query.expanduser())
            targets = protein_records(args.target.expanduser())
            chains, count = queries + targets, len(queries) * len(targets)
            pairs = product(queries, targets)
        write_inputs(pairs, chains, msa, output, args.format)
        print(f"Exported {count} {args.format} input(s) to {output}")
        return 0
    except (ValueError, OSError) as exc:
        parser.exit(1, f"export: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
