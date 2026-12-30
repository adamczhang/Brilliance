"""Compatibility shim: canonical model patch resolver lives in ../engine/model_plugins.py.

Old updaters and MANIFEST.json require this path; imports and private monkeypatches
must reach the one canonical module shared by Desktop, benchmarks and the CLI.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) != sys.path[0]:
    sys.path.insert(0, str(_ROOT))
import engine

if Path(engine.__file__).resolve().parent != (_ROOT / "engine").resolve():
    raise ImportError("refusing untrusted engine package: " + engine.__file__)

from engine import model_plugins as _canonical

sys.modules[__name__] = _canonical
