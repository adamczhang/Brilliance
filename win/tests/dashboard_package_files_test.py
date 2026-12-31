"""stage-desktop.ps1 copies the Dashboard from an explicit list: every module the Dashboard imports
from its own folder, and every script and stylesheet index.html loads, must be on it."""
import ast
import re
import subprocess
import sys
import unittest
from pathlib import Path

WIN = Path(__file__).resolve().parents[1]
DASHBOARD = WIN / "dashboard"
STAGE = (WIN / "app/stage-desktop.ps1").read_text(encoding="utf-8")


def packaged():
    # Standalone Desktop never runs win/package.ps1, so only this list counts.
    block = re.search(r"foreach \(\$file in \(?('dashboard\.py'[^)]*?)\)?\) \{", STAGE, re.S)
    assert block, "stage-desktop.ps1's Dashboard file list was not found"
    return set(re.findall(r"'([^']+)'", block[1]))


def local_imports(path, seen):
    if path.name in seen:
        return
    seen.add(path.name)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else \
            [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else []
        for name in names:
            module = DASHBOARD / f"{name.split('.')[0]}.py"
            if module.is_file():
                local_imports(module, seen)


class PackageFilesTests(unittest.TestCase):
    def test_standalone_staging(self):
        entry = (WIN / "app/package-desktop.ps1").read_text(encoding="utf-8")
        self.assertIn("-Standalone", entry)
        self.assertIn("--desktop-only", entry)
        self.assertRegex(STAGE, r"(?m)^\s*& .*'build\.ps1'[^\n]*-OutDir\b")
        self.assertNotIn("-DesktopOnly", STAGE)
        self.assertTrue((WIN / "updater/build.ps1").is_file())
        self.assertIn("'README-desktop.txt'", STAGE)
        self.assertTrue((WIN / "app/README-desktop.txt").is_file())
        stems = (WIN / "cmake/rank-modules.txt").read_text(encoding="utf-8").splitlines()
        rank_files = [f"brl_{stem}.{ext}" for stem in ("engine", *stems) for ext in ("dll", "map")]
        for item in ("BetterBenchDir", "stage-betterbench.ps1", "STACKS.md", "VALIDATE-RDNA4.md",
                     "VALIDATE-GFX1200.md", "brl-stacks.exe", "radiance.map", *rank_files, "rank-modules.txt", "resolve-stacks.py"):
            self.assertNotIn(item.lower(), (entry + STAGE).lower())
        self.assertNotRegex(STAGE, r"(?i)Copy-Item[^\n]*Updater\.exe")
        calls = re.findall(r"(?m)^\s*& .*'stage-python\.ps1'.*$", STAGE)
        self.assertEqual(len(calls), 1)
        self.assertIn("-Server", calls[0])
        standalone = re.findall(r"(?ms)^if \(\$Standalone\) \{(.*?)^\}", STAGE)
        self.assertTrue(any(calls[0].strip() in block for block in standalone))
        # Full and Server share the package generator. Only standalone needs a raw catalog copy.
        copies = re.findall(r"(?m)^ *Copy-Item .*model-catalog\.json.*$", STAGE)
        self.assertEqual(len(copies), 1)
        self.assertTrue(any(copies[0] in block for block in standalone))

    def test_dashboard_and_adapters_import_without_optional_packages(self):
        code = """
import sys
sys.path.insert(0, sys.argv[1])
class RejectOptional:
    def find_spec(self, fullname, path, target=None):
        if fullname in ('betterbench', 'numpy', 'tkinter'):
            raise AssertionError('unexpected Desktop startup import: ' + fullname)
sys.meta_path.insert(0, RejectOptional())
import dashboard, benchmark_runner, benchmark_cli
"""
        subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(DASHBOARD)], check=True)

    def test_management_import_boundaries(self):
        # Check lazy imports too. A Desktop-only start does not exercise
        # downloads or profile resolution and Server has no dashboard package.
        sys.path.insert(0, str(WIN))
        try:
            from engine import components
        finally:
            sys.path.pop(0)
        shared = set(components.SHARED_MODULES)
        server = set(components.SERVER_MODULES)
        folder = WIN / "engine"
        self.assertEqual(server, {p.name for p in folder.glob("*.py")} | {"forward.ps1"})
        for path in [*folder.glob("*.py"), *DASHBOARD.glob("*.py")]:
            local = path.parent == folder
            allowed = shared if not local or path.name in shared else server
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    base = ("engine" if node.level else "") + ("." if node.level and node.module else "")
                    base += node.module or ""
                    names = ["engine." + a.name for a in node.names] if base == "engine" else [base]
                else:
                    continue
                for name in names:
                    top, _, rest = name.partition(".")
                    if top == "engine":
                        if rest:
                            self.assertIn(rest.split(".")[0] + ".py", allowed, (path, name))
                    elif local:
                        self.assertIn(top, sys.stdlib_module_names, (path, name))

    def test_imported_modules_are_packaged(self):
        seen = set()
        local_imports(DASHBOARD / "dashboard.py", seen)
        # The worker and CLI bridge start as scripts, outside dashboard.py's import graph.
        local_imports(DASHBOARD / "benchmark_runner.py", seen)
        local_imports(DASHBOARD / "benchmark_cli.py", seen)
        self.assertEqual(sorted(seen - packaged()), [])

    def test_page_assets_are_packaged(self):
        page = (DASHBOARD / "index.html").read_text(encoding="utf-8")
        assets = set(re.findall(r'(?:src|href)="/([\w.-]+\.(?:js|css))"', page))
        for script in [name for name in assets if name.endswith(".js")]:
            assets |= set(re.findall(r'from "\./([\w.-]+\.js)"', (DASHBOARD / script).read_text(encoding="utf-8")))
        self.assertTrue({"chat.css", "chat.js", "dashboard.css", "dashboard.js"} <= assets, assets)
        self.assertFalse([name for name in packaged() if name.startswith(("goose", "discover", "updates."))])
        self.assertTrue({"upi_chat.py", "profile_fit.py", "verified_models.py", "attachments.py"} <= packaged())
        self.assertEqual(sorted(assets - packaged()), [])


if __name__ == "__main__":
    unittest.main()
