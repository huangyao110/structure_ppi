"""Compatibility entry point for the optional MSA migration tool."""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.rename_msa import main

    raise SystemExit(main())
