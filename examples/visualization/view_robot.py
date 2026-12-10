"""View any supported robot GLB visual model in Genesis."""

from __future__ import annotations

import sys

from ufactory.cli.view_robot import main


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
