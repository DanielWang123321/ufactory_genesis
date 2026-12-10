"""Standalone viewer for supported UFACTORY flange tools and mounting plates."""

from __future__ import annotations

import sys

from ufactory.cli.view_tool import main


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
