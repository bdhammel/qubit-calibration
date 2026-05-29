"""Make the package importable when running pytest from the repo root.

If the package isn't pip-installed, add the project dir (which contains the
inner ``calibration_envs/`` package) to sys.path so ``import calibration_envs``
works.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))
