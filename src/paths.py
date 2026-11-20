"""The private path settings (``data_paths.py`` at the repository root)."""
import importlib
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
try:
    P = importlib.import_module("data_paths")
except ModuleNotFoundError:
    raise SystemExit("data_paths.py not found: copy data_paths.example.py to data_paths.py "
                     "and fill in the paths.") from None
