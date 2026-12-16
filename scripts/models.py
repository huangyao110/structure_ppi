"""Print the model registry without loading prediction backends."""

import argparse
from unicodedata import east_asian_width

if __package__:
    from . import config
else:
    import config


def display_width(text):
    """Chinese headings occupy two terminal columns per character."""
    return sum(2 if east_asian_width(char) in ("W", "F") else 1 for char in text)


def model_table():
    rows = [("模型", "版本 / 规格", "--model 名称", "短别名", "支持 MSA")]
    for key, spec in config.MODELS.items():
        alias = min(spec.aliases, key=len, default="-")
        rows.append((spec.name, spec.release, key, alias, "是" if spec.supports_msa else "否"))

    widths = [max(map(display_width, column)) for column in zip(*rows)]
    lines = []
    for index, row in enumerate(rows):
        if index == 1:
            lines.append("-+-".join("-" * width for width in widths))
        cells = [value + " " * (width - display_width(value)) for value, width in zip(row, widths)]
        lines.append(" | ".join(cells).rstrip())
    return "\n".join(lines)


def main(argv=None):
    listing = (f"{model_table()}\n\n"
               "--model 可用表中的名称或短别名。支持 MSA 的模型默认开启比对。\n"
               f"SimpleFold2 可用 --sf-version 选择 {', '.join(config.SF2_VARIANTS)}。\n"
               f"权重目录  {config.weights_dir()}")
    parser = argparse.ArgumentParser(
        prog="structppi models", description="列出项目支持的模型和默认版本。",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=listing,
    )
    if __package__:
        from . import weights
    else:
        import weights
    weights.add_install_parser(parser.add_subparsers(dest="action"))
    args = parser.parse_args(argv)
    if args.action == "install":
        return weights.run_install(args, parser)
    print(listing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
