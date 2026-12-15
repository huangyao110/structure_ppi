"""Compatibility entry point. Use structppi export for new scripts."""

import sys

if __package__:
    from .export import main
else:
    from export import main

if __name__ == "__main__":
    raise SystemExit(main(['--format', 'proteinx'] + sys.argv[1:]))
