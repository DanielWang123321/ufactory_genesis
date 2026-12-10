"""Run the configuration-driven multi-robot packaging showcase."""

from __future__ import annotations

import sys

from ufactory.cli.packaging import main


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
