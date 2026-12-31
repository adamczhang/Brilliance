"""Resolve a validated local Brilliance engine for the Desktop dashboard.

The Desktop dashboard may ship with an engine (the full Brilliance ZIP) or run as a
separate app-only payload that connects to a local Brilliance installation chosen
in Settings. Engine resolution is independent of the Desktop's own assets, so a
managed action can never fall back to a relative engine folder.

Selection is stored under the user folder passed by --user-dir and is changed only
through the Dashboard's protected loopback POST channel. A side-by-side install's
``current`` (or ``current.old``) junction is resolved only to a physical direct
child of ``root/versions``; the stable installation root, never the resolved
version folder, is what gets saved.
"""

import importlib.util
import json
import os
import re
import stat
import sys
from pathlib import Path

import repo_aliases  # Establish Desktop's trusted engine package before importing shared helpers.
from engine import components, processes
from engine.settings import user_dir
from user_data import atomic_bytes

SELECTION_NAME = "desktop-engine.json"
MANIFEST_NAME = "MANIFEST.json"
REPARSE = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT
SHA256 = re.compile(r"[0-9a-f]{64}")
MANAGER = "engine/manage.py"
PYTHON = "runtime/python/python.exe"
MANIFEST_KEYS = ("bin/radiance.exe", MANAGER, PYTHON)
# Shared files a component-contract installation must supply as physical files.
COMPONENT_FILES = (
    "engine/model_plugins.py",
    "engine/model_header.py",
    "engine/ktq_packs.py",
)
MANAGEMENT_FILES = (
    "engine/__init__.py", "engine/serve.py", "engine/model_files.py", "engine/model_store.py", "engine/hfget.py",
    "engine/processes.py", "engine/settings.py", "engine/cards.py", "engine/activation.py",
    "engine/deprecation.py",
)
SIDE_BY_SIDE = ("current", "current.old")

NO_ENGINE_DETAIL = ("This Desktop copy has no local Brilliance engine. Choose a local Brilliance installation "
                    "in Settings, then reopen Brilliance.")
INVALID_SELECTION_DETAIL = ("The selected Brilliance installation is missing or incomplete. "
                            "Choose another installation or clear the selection in Settings, then reopen Brilliance.")
INCOMPATIBLE_DETAIL = ("This Desktop copy cannot use the selected Brilliance installation because its component "
                       "contract or shared files are incompatible. Choose an installation from this Brilliance "
                       "release, or clear the selection in Settings, then reopen Brilliance.")


class IncompatibleInstallation(ValueError):
    """The selected installation declares a component contract this Desktop cannot use."""


def _incompatible(reason):
    return IncompatibleInstallation(f"{INCOMPATIBLE_DETAIL} {reason}")


def is_unc(path):
    """Reject UNC / server-relative paths, which are never a local engine."""
    text = str(path)
    if text.startswith(("\\\\", "//")):
        return True
    if os.name == "nt":
        drive, _ = os.path.splitdrive(text)
        return not drive or drive.startswith("\\\\")
    return False


def physical(path):
    """True when path and every existing parent is real (no symlink or reparse point)."""
    path = Path(path)
    for item in (path, *path.parents):
        try:
            attrs = item.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            return False
        if stat.S_ISLNK(attrs.st_mode) or getattr(attrs, "st_file_attributes", 0) & REPARSE:
            return False
    return True


def _entry_ok(path, directory=False):
    if not physical(path):
        return False
    try:
        attrs = path.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(attrs.st_mode) if directory else stat.S_ISREG(attrs.st_mode)


def _manifest_data(path):
    if not _entry_ok(path):
        return None
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError, UnicodeError):
        return None
    return data if isinstance(data, dict) else None


def _component_validator():
    """Load Desktop's own trusted contract helper; never import code from a selected install."""
    helper = Path(__file__).resolve().parent.parent / "engine" / "components.py"
    if not physical(helper) or not _entry_ok(helper):
        return None
    spec = importlib.util.spec_from_file_location("_desktop_engine_components", helper)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except (OSError, ValueError, SyntaxError):
        return None
    return getattr(module, "validate_manifest", None)


def _check_components(data, candidate):
    """Only Full installations predate the shared component contract."""
    if "components" not in data:
        if data.get("edition", "full") != "full":
            raise _incompatible("The selected edition requires a component contract.")
        return
    validator = _component_validator()
    if validator is None:
        raise _incompatible("Desktop's component contract checker is unavailable.")
    try:
        validator(data)
    except ValueError as error:
        raise _incompatible(f"Component contract rejected: {error}") from error
    for name in COMPONENT_FILES:
        if not _entry_ok(candidate / name):
            raise _incompatible(f"Required shared component {name} is missing or not a physical file.")


def _engine_files_ok(candidate):
    data = _manifest_data(candidate / MANIFEST_NAME)
    if data is None:
        return False
    files = data.get("files")
    if not (isinstance(files, dict)
            and all(isinstance(files.get(name), str) and SHA256.fullmatch(files[name])
                    for name in MANIFEST_KEYS)):
        return False
    try:
        images = components.rank_images(data, current="verified_inputs" in data or "developer_inputs" in data)
    except ValueError:
        return False
    if not all(_entry_ok(candidate / name) for name in (*images, MANAGER, PYTHON, *MANAGEMENT_FILES)):
        return False
    if not any(_entry_ok(candidate / name) for name in ("libexec/brilliance/repo-aliases.json",
                                                       "libexec/repo-aliases.json")):
        return False
    if not (_entry_ok(candidate / "profiles", directory=True) and any((candidate / "profiles").glob("*.yaml"))):
        return False
    _check_components(data, candidate)
    return True


def _same(left, right):
    return os.path.normcase(os.path.normpath(str(left))) == os.path.normcase(os.path.normpath(str(right)))


def _resolve_active_junction(stable, name):
    """Resolve a single ``current``/``current.old`` junction to root/versions/<version>."""
    link = stable / name
    try:
        attrs = link.lstat()
    except OSError:
        return False, None
    linked = stat.S_ISLNK(attrs.st_mode) or bool(getattr(attrs, "st_file_attributes", 0) & REPARSE)
    if not linked:
        raise ValueError("The active installation link is not a valid junction.")
    try:
        target_text = os.readlink(link)
    except OSError as error:
        raise ValueError("The active installation link cannot be read.") from error
    if target_text.startswith("\\\\?\\"):
        target_text = target_text[4:]
    target = Path(target_text)
    if not target.is_absolute():
        target = stable / target
    target = Path(os.path.normpath(str(target)))
    versions = Path(os.path.normpath(str(stable / "versions")))
    if not _same(target.parent, versions) or _same(target, versions) or not target.name:
        raise ValueError("The active installation link escapes root/versions.")
    if not physical(target) or not _entry_ok(target, directory=True):
        raise ValueError("The active installation version is not a physical directory.")
    return True, target


def validate_installation(root):
    """Return (stable root, physical engine root) for a local installation.

    Flat installations have the manifest and engine files directly in root.
    Side-by-side installations keep them in ``root/versions/<version>`` with a
    ``current`` (preferred) or ``current.old`` junction. ``current.old`` is used
    only when ``current`` is absent; an invalid ``current`` fails closed.
    """
    path = Path(root)
    if not path.is_absolute() or is_unc(path) or ".." in path.parts:
        raise ValueError("Choose a local absolute path to a Brilliance installation.")
    if not physical(path):
        raise ValueError("The selected Brilliance installation contains a link or reparse point.")
    stable = Path(os.path.normpath(str(path)))
    if not stable.is_dir():
        raise ValueError("The selected Brilliance installation folder does not exist.")
    for name in SIDE_BY_SIDE:
        exists, candidate = _resolve_active_junction(stable, name)
        if not exists:
            continue
        if candidate is None or not candidate.is_relative_to(stable) or not _engine_files_ok(candidate):
            raise ValueError("The selected folder is not a complete local Brilliance installation.")
        return stable, candidate
    if not _engine_files_ok(stable):
        raise ValueError("The selected folder is not a complete local Brilliance installation.")
    return stable, stable


def validate_engine_root(root):
    """Validate an installation and return its physical engine root."""
    return validate_installation(root)[1]


def engine_executable(root):
    """The validated engine executable for a resolved engine root."""
    exe = Path(root) / "bin/radiance.exe"
    if not _entry_ok(exe):
        raise ValueError("The local Brilliance engine executable is unavailable.")
    return exe


def is_source_tree(win):
    """Preserve the development checkout's source flow (no MANIFEST.json)."""
    win = Path(win)
    return (processes.is_source_tree(win)
            and (win.parent / "CMakeLists.txt").is_file()
            and (win / MANAGER).is_file()
            and (win / "dashboard" / "dashboard.py").is_file())


def management_command(root, command, args, *, source=False):
    """Run the validated installation's manager with its own isolated interpreter."""
    root = Path(root)
    python = root / PYTHON
    if source:
        if not is_source_tree(root):
            raise ValueError("The Brilliance development checkout is no longer available.")
        toolchain = root.parent / ".toolchain/python/python.exe"
        python = toolchain if toolchain.is_file() else Path(sys.executable)
    elif not (_entry_ok(python) and _entry_ok(root / MANAGER)):
        raise ValueError(INVALID_SELECTION_DETAIL)
    return [str(python), "-I", "-B", str(root / MANAGER), command, *args]


def source_executable(win):
    """Only probe the launcher's chosen executable if it is a physical file."""
    candidate = processes.launch_executable(Path(win))
    return str(candidate) if _entry_ok(candidate) else None


def selection_path(user_dir):
    return Path(user_dir) / "dashboard" / SELECTION_NAME


def engine_user_dir(engine, desktop_user):
    """Match serve.py for a selected Server, including a pinned versions/<version> root."""
    if engine["source"] == "selected":
        return user_dir(Path(engine["root"]))
    return desktop_user


def read_selection(user_dir):
    """Return the saved explicit stable root string, or None when no selection exists."""
    path = selection_path(user_dir)
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, UnicodeError) as error:
        raise ValueError("The saved engine selection cannot be read.") from error
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise ValueError("The saved engine selection has an unsupported format.")
    selected = data.get("root")
    if selected is None or selected == "":
        return None
    if not isinstance(selected, str):
        raise ValueError("The saved engine selection has an invalid path.")
    return selected


def write_selection(user_dir, root):
    """Validate and save (or clear with ''/None) the stable explicit engine root."""
    if root is None or root == "":
        value = None
    elif isinstance(root, str):
        stable, _engine = validate_installation(root)
        value = str(stable)
    else:
        raise ValueError("Choose a local absolute path to a Brilliance installation.")
    path = selection_path(user_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(path, (json.dumps({"schema": 1, "root": value}, ensure_ascii=False) + "\n").encode("utf-8"))
    return value


def _selection_failure(error):
    if isinstance(error, IncompatibleInstallation):
        return "incompatible-selection", str(error)
    return "invalid-selection", INVALID_SELECTION_DETAIL


def _installed_version(root):
    """Installed engine version from its MANIFEST, when available."""
    data = _manifest_data(Path(root) / MANIFEST_NAME)
    version = data.get("brilliance") if data else None
    return version if isinstance(version, str) and version.strip() else None


def _connected(root, stable, source, selection=None):
    exe = source_executable(root) if source == "source" else str(engine_executable(root))
    return {"connected": True, "root": str(root), "exe": exe, "selection": selection,
            "installation": str(stable), "source": source, "reason": "", "detail": "",
            "version": _installed_version(root)}


def resolve_engine(options, win, user_dir=None):
    """Resolve the engine for this Dashboard process into a plain status dict."""
    win = Path(win)
    if hasattr(options, "engine_root"):
        # A queued benchmark must never follow a later selection, even if its own path is missing.
        root = engine_for_worker(options.engine_root, win)
        return _connected(root, options.engine_root, "source" if is_source_tree(root) else "selected")
    user = Path(user_dir) if user_dir is not None else Path(getattr(options, "user_dir", None) or (win / "user"))
    selected = None
    try:
        selected = read_selection(user)
    except ValueError:
        return {"connected": False, "root": None, "exe": None, "selection": None, "installation": None,
                "source": None, "reason": "invalid-selection", "detail": INVALID_SELECTION_DETAIL,
                "version": None}
    if selected is not None:
        try:
            stable, root = validate_installation(selected)
        except (OSError, ValueError) as error:
            reason, detail = _selection_failure(error)
            return {"connected": False, "root": None, "exe": None, "selection": selected, "installation": None,
                    "source": None, "reason": reason, "detail": detail, "version": None}
        return _connected(root, stable, "selected", selected)
    try:
        stable, root = validate_installation(win)
    except IncompatibleInstallation as error:
        return {"connected": False, "root": None, "exe": None, "selection": None, "installation": None,
                "source": None, "reason": "incompatible-selection", "detail": str(error), "version": None}
    except (OSError, ValueError):
        stable, root = None, None
    if root is not None:
        return _connected(root, stable, "packaged")
    if is_source_tree(win):
        return _connected(win, win, "source")
    return {"connected": False, "root": None, "exe": None, "selection": None, "installation": None,
            "source": None, "reason": "no-engine", "detail": NO_ENGINE_DETAIL, "version": None}


def validate_forced_root(root, win=None):
    """Validate an explicitly configured engine root, allowing only the development tree as source."""
    try:
        return validate_installation(root)[1]
    except (OSError, ValueError):
        if win is not None and _same(root, win) and is_source_tree(win):
            return Path(os.path.normpath(str(root)))
        raise


def engine_for_worker(root, win=None):
    """Validate the engine root stored in a benchmark run; strict for packaged installs."""
    if not root:
        raise ValueError("This benchmark has no local Brilliance engine. Choose one in Settings and reopen Brilliance.")
    return validate_forced_root(root, win)
