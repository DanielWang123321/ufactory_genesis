"""Generic FK verification: Genesis URDF vs xArm Python SDK."""

from __future__ import annotations

import sys

from ufactory.cli.kinematics import main_fk


if __name__ == "__main__":
    raise SystemExit(main_fk(sys.argv[1:]))
