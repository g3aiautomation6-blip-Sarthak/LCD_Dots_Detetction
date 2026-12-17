"""Where the tester finds its files, both when run from source and as a packaged program
(PyInstaller build on Windows or on a Raspberry Pi).

BUNDLE   read-only files shipped with the program (web page template, default test plan)
HOME     the folder the user works in: next to the program when packaged, the project folder
         when run from source.  Editable and output files live here:
           config/test_plan.json   (copied from the default on first start, then yours to edit)
           runs/                    (one folder per board tested in the web app)
           reference images/        (photos saved by the camera setup tool)
"""

import shutil
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
if FROZEN:
    BUNDLE = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    HOME = Path(sys.executable).resolve().parent
else:
    BUNDLE = HOME = Path(__file__).resolve().parent.parent

TEMPLATES = BUNDLE / "webapp" / "templates"
RUNS = HOME / "runs"
REFERENCE_IMAGES = HOME / "reference images"
_DEFAULT_PLAN = BUNDLE / "config" / "test_plan.json"
_USER_PLAN = HOME / "config" / "test_plan.json"


def plan_path():
    """The test plan to use: the editable copy next to the program (created from the default
    the first time), else the default shipped with it."""
    if not _USER_PLAN.exists() and _DEFAULT_PLAN.exists() and _USER_PLAN != _DEFAULT_PLAN:
        try:
            _USER_PLAN.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_DEFAULT_PLAN, _USER_PLAN)
        except OSError:                      # read-only install folder: use the shipped plan
            return _DEFAULT_PLAN
    return _USER_PLAN if _USER_PLAN.exists() else _DEFAULT_PLAN
