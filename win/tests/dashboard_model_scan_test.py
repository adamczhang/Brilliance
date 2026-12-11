"""Model scan tests using temporary directories or explicitly named model roots."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
import model_scan
from user_data import UserData


def wait_for_scan(scan):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = scan.snapshot()
        if status["phase"] != "scanning":
            return status
        time.sleep(0.025)
    raise TimeoutError("Model scan did not finish.")


@unittest.skipUnless(os.name == "nt", "Windows scanner")
class ScanTest(unittest.TestCase):
    def test_scoped_scan_checks_headers_and_preserves_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "only"
            models.mkdir()
            valid = models / "モデル.RAD"
            with valid.open("wb") as handle:
                handle.write(b"RAD1")
                handle.truncate(2**20)
            (models / "bad.rad").write_bytes(b"GGUF")
            target = root / "unrelated"
            target.mkdir()
            (target / "unrelated.rad").write_bytes(b"RAD1")
            for path in (models / ".git", models / "node_modules", models / "AppData/Local/Cache",
                         models / "Windows", models / "Program Files custom", models / "private",
                         models / "ProgramData", models / "$Recycle.Bin", models / "System Volume Information"):
                path.mkdir(parents=True)
                (path / "skip.rad").write_bytes(b"RAD1")
            alias = models / "alias"
            subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/j", str(alias), str(target)],
                           check=True, stdout=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
            scan = model_scan.ModelScan(UserData(root / "user"))
            scan.configure([str(models), str(models / "AppData")],
                           [str(models / "private")])
            opened = []
            open_header = model_scan.header_stream

            def observe_header(path):
                opened.append(path.name)
                return open_header(path)

            try:
                with patch.object(model_scan, "header_stream", observe_header):
                    scan.start("folders")
                    self.assertEqual(wait_for_scan(scan)["phase"], "complete")
                self.assertCountEqual(opened, [valid.name, "bad.rad"])
                self.assertEqual(scan.catalog(), [{"path": str(valid), "name": valid.name, "bytes": 2**20}])
                self.assertEqual(json.loads(scan.file.read_bytes())["models"], scan.catalog())
                restarted = model_scan.ModelScan(scan.data)
                self.assertEqual(restarted.snapshot()["phase"], "idle")
                self.assertEqual(restarted.catalog(), scan.catalog())
                valid.unlink()
                self.assertEqual(restarted.catalog(), [])
                self.assertEqual(model_scan.scan_roots([alias], []), [])
            finally:
                alias.rmdir()

    def test_cancel_keeps_last_completed_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scan = model_scan.ModelScan(UserData(root / "user"))
            scan.configure([str(root)], [])
            scan.start("folders")
            self.assertEqual(wait_for_scan(scan)["phase"], "complete")
            saved = scan.file.read_bytes()
            (root / "new.rad").write_bytes(b"RAD1")
            with patch.object(scan, "progress", side_effect=lambda *_: scan.cancel()):
                scan.start("folders")
                self.assertEqual(wait_for_scan(scan)["phase"], "cancelled")
            self.assertEqual(scan.file.read_bytes(), saved)

    def test_broad_scans_require_explicit_scope_even_after_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scan = model_scan.ModelScan(UserData(root / "user"), lambda: [Path(root.anchor), root])
            (root / "known.rad").write_bytes(b"RAD1")
            with self.assertRaisesRegex(ValueError, "explicitly scan"):
                scan.start("drives")
            scan.start("known")
            result = wait_for_scan(scan)
            self.assertEqual((result["phase"], result["roots"]), ("complete", [str(root)]))
            scan.configure([], [], "drives")
            with self.assertRaisesRegex(ValueError, "explicitly scan"):
                scan.start(None)
            with patch.object(model_scan, "scan_roots", return_value=[root]) as roots:
                scan.start("drives")
                self.assertEqual(wait_for_scan(scan)["phase"], "complete")
                roots.assert_called_once_with([], [], fixed_drives=True)


def scan_local_roots(paths, exclude):
    exclusions = list(map(model_scan.local_scan_path, exclude))
    roots = model_scan.scan_roots(paths, exclusions)
    if not roots:
        raise SystemExit("No eligible local model roots.")
    with model_scan.background_io():
        matches = model_scan.walk(roots, exclusions, threading.Event(), lambda *_: None)
    assert matches and all(any(root in Path(item["path"]).parents for root in roots) for item in matches)
    assert len({os.path.normcase(item["path"]) for item in matches}) == len(matches)
    print(f"Found {len(matches)} unique containers in {len(roots)} local model roots.")
    print("RESULT local-model-scan pass")


if __name__ == "__main__":
    if "--scan-root" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--scan-root", type=Path, action="append", required=True)
        parser.add_argument("--exclude", action="append", default=[])
        args = parser.parse_args()
        scan_local_roots(args.scan_root, args.exclude)
    else:
        unittest.main()
