"""Stage the real management CLI under a temporary Windows package root."""
import os
from pathlib import Path
import shutil
import sys

WIN = Path(__file__).resolve().parents[1]


def install_manager(root):
    runtime = root / "runtime/python"
    engine = root / "engine"
    helpers = root / "libexec/brilliance"
    for directory in (runtime, engine, helpers):
        directory.mkdir(parents=True, exist_ok=True)
    for module in (WIN / "engine").glob("*.py"):
        shutil.copyfile(module, engine / module.name)
    shutil.copyfile(WIN / "engine/forward.ps1", engine / "forward.ps1")
    for source in (WIN / "libexec/model-catalog.json", WIN / "libexec/repo-aliases.json", WIN / "cmake/package.tsv"):
        shutil.copyfile(source, helpers / source.name)
    shutil.copyfile(WIN / "serve.ps1", root / "serve.ps1")
    # Keep the fixture small and safe to delete recursively. Only the stdlib is shared,
    # through Python's isolated path file, with no directory links to the toolchain.
    base = WIN.parent / ".toolchain/python"
    if not (base / "python.exe").is_file():
        base = Path(sys.base_prefix)
    if os.name == "nt":
        shutil.copyfile(base / "python.exe", runtime / "python.exe")
        for dll in (*base.glob("python*.dll"), *base.glob("vcruntime*.dll")):
            shutil.copyfile(dll, runtime / dll.name)
        paths = [base / "Lib", base / "DLLs", *base.glob("python*.zip")]
        (runtime / "python._pth").write_text("".join(f"{p}\n" for p in paths), encoding="utf-8")
    else:
        shutil.copy(sys.executable, runtime / "python.exe")


if __name__ == "__main__":
    install_manager(Path(sys.argv[1]))
