"""Desktop compatibility view of the shared repository map for the selected installation."""

import sys
from pathlib import Path

# Import code only from Desktop. The selected engine supplies data, never modules.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) != sys.path[0]:
    sys.path.insert(0, str(_ROOT))
import engine

if Path(engine.__file__).resolve().parent != (_ROOT / "engine").resolve():
    raise ImportError("refusing untrusted engine package: " + engine.__file__)

from engine import model_files

_bound_win = _ROOT


def bind(win):
    """Bind alias lookup to the selected engine root, or None when disconnected."""
    global _bound_win
    root = Path(win) if win is not None else None
    if root != _bound_win:
        _bound_win = root
        model_files.clear_alias_cache()


def entries():
    return model_files.repo_aliases(_bound_win)


def names(repo):
    return model_files.repo_names(_bound_win, repo)


def canonical(repo):
    return names(repo)[0]


def checked(folder, repo, file):
    return model_files.checked(_bound_win, folder, repo, file)


def copy_under_other_name(raw):
    return model_files.copy_under_other_name(_bound_win, raw)


def held_folder(store, repo, file):
    return model_files.held_folder(_bound_win, store, repo, file)
