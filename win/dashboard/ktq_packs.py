"""Compatibility shim: canonical KTQ pack module lives in ../engine/ktq_packs.py."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) != sys.path[0]:
    sys.path.insert(0, str(_ROOT))
import engine

if Path(engine.__file__).resolve().parent != (_ROOT / "engine").resolve():
    raise ImportError("refusing untrusted engine package: " + engine.__file__)

from engine import ktq_packs as _canonical

sys.modules[__name__] = _canonical
