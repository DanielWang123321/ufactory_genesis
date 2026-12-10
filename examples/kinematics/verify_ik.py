"""Generic IK verification: Genesis URDF vs xArm Python SDK."""

from __future__ import annotations

import sys

from ufactory.cli.kinematics import main_ik


if __name__ == "__main__":
    raise SystemExit(main_ik(sys.argv[1:]))
