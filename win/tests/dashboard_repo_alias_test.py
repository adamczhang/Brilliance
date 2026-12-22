"""The Desktop and renamed Hugging Face repositories (win/libexec/repo-aliases.json, win/dashboard/repo_aliases.py).

A repository its owner renamed is one model under both names. Local files and the profile list find a copy in
either name's folder and use it where it is; a profile's download goes to the current name's folder; a missing
companion's complete fetch counts under either name; Discover matches a profile to the Hub's repo under either
name. Fixture files only: a small map naming a fake rename, and small fake containers. No network, no card.
"""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
import catalog  # noqa: E402
import discover  # noqa: E402
import repo_aliases  # noqa: E402

OLD, NEW = "brl-old/model", "brl-new/model"
FILE = "m.rad"
BODY = b"RAD1" + bytes(range(256)) * 8
SHA = hashlib.sha256(BODY).hexdigest()
REV = "0123456789abcdef0123456789abcdef01234567"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class RenamedRepoTest(unittest.TestCase):
    def setUp(self):
        base = os.environ.get("RAD_TEST_TMPDIR")
        if base:
            Path(base).mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="brl-repo-alias-", dir=base))
        self.map = write(self.tmp / "aliases.json", json.dumps({"schema": "brilliance-repo-aliases/1", "renamed": [
            {"from": OLD, "to": NEW, "verified": [{"revision": REV, "file": FILE, "bytes": len(BODY), "sha256": SHA}]}]}).encode())
        self.saved = os.environ.get("BRILLIANCE_REPO_ALIASES_TEST")
        os.environ["BRILLIANCE_REPO_ALIASES_TEST"] = str(self.map)
        self.store = self.tmp / "store"
        self.store.mkdir()
        self.win = self.tmp / "win"
        (self.win / "profiles").mkdir(parents=True)

    def tearDown(self):
        if self.saved is None:
            os.environ.pop("BRILLIANCE_REPO_ALIASES_TEST", None)
        else:
            os.environ["BRILLIANCE_REPO_ALIASES_TEST"] = self.saved
        for p in sorted(self.tmp.rglob("*"), reverse=True):
            p.rmdir() if p.is_dir() else p.unlink()
        self.tmp.rmdir()

    def profile(self, configured_repo=NEW, fetch_repo=NEW, extra=""):
        path = self.win / "profiles" / "glimmer.yaml"
        model = (self.store / configured_repo / FILE).as_posix()
        path.write_text(f"# brilliance-fetch: {fetch_repo} {REV} {FILE}\n{extra}server:\n  port: 8000\nmodels:\n"
                        f"  glimmer:\n    model: {model}\n    tp: 2\n", encoding="utf-8")
        return catalog.Profile(path, "Glimmer", "Built-in", 34.0)

    def detected(self, prof, roots=None):
        info = prof.info([self.store] if roots is None else roots, self.win)
        return info["entries"][0]["detected"], info

    # ------------------------------------------------------------------ the map
    def test_both_names_resolve_to_one_model(self):
        self.assertEqual(repo_aliases.names(OLD), [NEW, OLD])
        self.assertEqual(repo_aliases.names(NEW.upper()), [NEW, OLD])
        self.assertEqual(repo_aliases.canonical(OLD), NEW)
        self.assertEqual(repo_aliases.names("someone/else"), ["someone/else"])

    def test_the_shipped_map_has_the_known_renames_and_no_chains(self):
        os.environ.pop("BRILLIANCE_REPO_ALIASES_TEST")
        shipped = json.loads((Path(__file__).resolve().parents[1] / "libexec" / "repo-aliases.json").read_text(encoding="utf-8"))
        froms = {e["from"].casefold() for e in shipped["renamed"]}
        for e in shipped["renamed"]:
            self.assertNotIn(e["to"].casefold(), froms, "a current name is never also an old name")
            for v in e["verified"]:
                self.assertRegex(v["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(v["revision"], r"^[0-9a-f]{40}$")
                self.assertIsInstance(v["bytes"], int)
        self.assertEqual(repo_aliases.canonical("Danielkgr/Muse-Glimmer-1.5-30B-Radiance"),
                         "Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance")
        self.assertEqual(repo_aliases.canonical("dad-vibes/Relic-Y2K-20B-Chat-IQ8R-V4-rad"),
                         "dad-vibes/ChatY2K-IQ8R-V4-Radiance")
        os.environ["BRILLIANCE_REPO_ALIASES_TEST"] = str(self.map)

    # ------------------------------------------------------------------ the four cases
    def test_old_folder_only_is_used_in_place(self):
        old = write(self.store / OLD / FILE, BODY)
        found, _ = self.detected(self.profile())
        self.assertEqual(Path(found), old.resolve())
        self.assertFalse((self.store / NEW).exists(), "nothing is moved, renamed or created")

    def test_new_folder_only(self):
        new = write(self.store / NEW / FILE, BODY)
        found, _ = self.detected(self.profile())
        self.assertEqual(Path(found), new.resolve())

    def test_both_folders_prefer_the_current_name(self):
        write(self.store / OLD / FILE, BODY)
        new = write(self.store / NEW / FILE, BODY)
        found, _ = self.detected(self.profile())
        self.assertEqual(Path(found), new.resolve())

    def test_neither_folder_plans_the_download_into_the_current_name(self):
        found, info = self.detected(self.profile(fetch_repo=OLD))
        self.assertIsNone(found)
        model = next(d for d in info["downloads"] if d["kind"] == "model")
        self.assertEqual(repo_aliases.canonical(model["repo"]), NEW)

    # ------------------------------------------------------------------ checks before a copy is used
    def test_an_old_copy_of_another_size_is_not_used(self):
        write(self.store / OLD / FILE, BODY[:-1])
        found, _ = self.detected(self.profile(), roots=[])
        self.assertIsNone(found)

    def test_a_record_with_another_sha256_is_not_used(self):
        write(self.store / OLD / FILE, BODY)
        write(self.store / OLD / (".hfget-manifest-" + FILE), f"sha256:{'0' * 64}\t{FILE}\n".encode())
        found, _ = self.detected(self.profile(), roots=[])
        self.assertIsNone(found)
        write(self.store / OLD / (".hfget-manifest-" + FILE), f"{SHA}\t{FILE}\n".encode())
        found, _ = self.detected(self.profile(), roots=[])
        self.assertEqual(Path(found), (self.store / OLD / FILE).resolve())

    def test_a_configured_old_path_finds_the_current_folder(self):
        # A profile written before the rename (model: under the old name) still finds a copy fetched since.
        new = write(self.store / NEW / FILE, BODY)
        found, _ = self.detected(self.profile(configured_repo=OLD, fetch_repo=OLD), roots=[])
        self.assertEqual(Path(found), new.resolve())

    # ------------------------------------------------------------------ companions and the store record
    def test_a_complete_fetch_counts_under_either_name(self):
        self.assertIsNone(repo_aliases.held_folder(self.store, NEW, "d.rad"))
        write(self.store / OLD / "d.rad", b"x")
        write(self.store / OLD / ".hfget-manifest-d.rad", b"1\td.rad\n")
        self.assertEqual(repo_aliases.held_folder(self.store, NEW, "d.rad"), self.store / OLD)
        write(self.store / NEW / ".hfget-manifest-d.rad", b"1\td.rad\n")
        self.assertEqual(repo_aliases.held_folder(self.store, OLD, "d.rad"), self.store / NEW)

    def test_companion_plan_uses_a_drafter_fetched_under_the_old_name(self):
        text = (f"# brilliance-fetch-draft: {NEW} {REV} d.rad\nmodels:\n  glimmer:\n"
                f"    model: {(self.store / NEW / FILE).as_posix()}\n    draft-model: {(self.tmp / 'nowhere' / 'd.rad').as_posix()}\n")
        downloads = [catalog.download_info("draft", NEW, REV, "d.rad")]
        missing, _ = catalog.companion_plan(text, downloads, None, str(self.store), self.win)
        self.assertEqual(len(missing), 1)
        drafter = write(self.store / OLD / "d.rad", b"x")
        write(self.store / OLD / ".hfget-manifest-d.rad", b"1\td.rad\n")
        missing, resolved = catalog.companion_plan(text, downloads, None, str(self.store), self.win)
        self.assertEqual((missing, resolved["draft"]), ([], drafter.resolve()))

    # ------------------------------------------------------------------ Discover
    def test_discover_matches_the_profile_under_either_name(self):
        entry = {"profile": "glimmer", "title": "Glimmer", "source": "Built-in", "recommended": True,
                 "downloads": [catalog.download_info("model", OLD, REV, FILE)],
                 "entries": [{"id": "glimmer", "capability": None, "configured": f"D:/models/hf/{OLD}/{FILE}",
                              "detected": None, "detected_bytes": None, "defaults": {"tp": "2"}}]}
        for repo in (OLD, NEW):
            with self.subTest(repo=repo):
                row = discover.normalize({"id": repo, "downloads": 0, "likes": 0, "lastModified": "2026-12-01T10:00:00.000Z",
                                          "sha": "a" * 40, "tags": [], "gated": False, "private": False,
                                          "siblings": [{"rfilename": FILE, "size": len(BODY)}]})
                cards = [{"bus": b, "name": "R9700", "bytes": 32 << 30, "integrated": False} for b in (3, 9)]
                described = discover.describe(row, [entry], {"museglimmer"}, cards)
                self.assertEqual(described["action"].get("profile"), "glimmer")


if __name__ == "__main__":
    unittest.main()
