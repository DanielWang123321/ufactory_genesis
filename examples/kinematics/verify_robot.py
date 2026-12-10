"""Generic Genesis verification for supported UFACTORY arms."""

from __future__ import annotations

import sys

from ufactory.cli.kinematics import main_verify_robot


if __name__ == "__main__":
    raise SystemExit(main_verify_robot(sys.argv[1:]))
