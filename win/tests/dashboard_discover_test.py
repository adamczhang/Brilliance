"""Discover in Local Models: Hugging Face lists of .rad repos, with no network.

fixtures/discover_hub.json holds anonymous Hub answers recorded on 2026-12-12 and trimmed to the
fields Discover reads. Each test answers Discover's requests from it (or from a small hand-made
answer) and counts them, so a test that would reach the network fails instead.
"""

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
import catalog  # noqa: E402
import discover  # noqa: E402
from discover import (MAX_CALLS, QUERIES, REFRESH_FLOOR, TTL, Discovery, HubError, containers, describe,  # noqa: E402
                      detail_url, family, fit, listing_url, normalize)

CHROME = os.getenv("BRILLIANCE_COMPOSER_TEST_CHROME")
FIXTURE = json.loads((Path(__file__).with_name("fixtures") / "discover_hub.json").read_text(encoding="utf-8"))
GIB = 1 << 30
SHA = "a" * 40
CARDS = [{"bus": bus, "name": "R9700", "bytes": 32 * GIB, "integrated": False} for bus in (3, 6, 9, 32)]


class Hub:
    """Answers Discover's requests from recorded or hand-made answers and records each URL."""

    def __init__(self, answers=None, fail=False):
        self.answers = FIXTURE["answers"] if answers is None else answers
        self.fail = fail
        self.urls = []
        self.lock = threading.Lock()

    def __call__(self, url):
        with self.lock:
            self.urls.append(url)
        if self.fail:
            raise HubError("fixture: no network")
        if url not in self.answers:
            raise HubError("fixture: not recorded")
        return copy.deepcopy(self.answers[url])


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


def entry(repo, files, downloads=0, likes=0, sizes=None, **extra):
    sizes = sizes or {}
    return {"id": repo, "downloads": downloads, "likes": likes, "lastModified": "2026-12-01T10:00:00.000Z",
            "sha": SHA, "tags": [], "gated": False, "private": False,
            "siblings": [{"rfilename": name, **({"size": sizes[name]} if name in sizes else {})} for name in files],
            **extra}


def profile(name, repo, file, tp=1, title=None, source="Built-in", recommended=False, kinds=()):
    downloads = [{"kind": "model", "repo": repo, "revision": SHA, "file": file,
                  "url": f"https://huggingface.co/{repo}/tree/{SHA}"}]
    downloads += [{"kind": kind, "repo": f"{repo}-{kind}", "revision": SHA, "file": f"{kind}.rad", "url": ""}
                  for kind in kinds]
    return {"profile": name, "title": title or name, "source": source, "recommended": recommended,
            "downloads": downloads,
            "entries": [{"id": name, "capability": None, "configured": f"D:/models/hf/{repo}/{file}",
                         "detected": None, "detected_bytes": None, "defaults": {"tp": str(tp)}}]}


QWEN4 = profile("qwen4-35b-1card-df2", "davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2",
                "qwen4-35b-a3b-iq4r-v4-df2.rad", title="Qwen4-35B-A3B", recommended=True)
QWEN4_2 = profile("qwen4-35b-iq8r-2card", "StillDeadcode/qwen4-35b-a3b-iq8r-rtn", "qwen4-35b-a3b-iq8r-df2.rad",
                  tp=2, title="Qwen4-35B-A3B IQ8R")
PLUGINS = {"qwen4exp_fp8", "qwen35_fp8", "gemma4", "deepseek41"}


class GatherTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)

    def test_recorded_lists_rank_by_hub_figures_and_keep_only_rad_repos(self):
        hub = Hub()
        snapshot = Discovery(self.folder, fetch=hub).snapshot()
        self.assertIsNone(snapshot["error"])
        self.assertLessEqual(len(hub.urls), MAX_CALLS)
        self.assertEqual(sorted(hub.urls[:len(QUERIES)]), sorted(listing_url(q) for q in QUERIES))
        repos = {r["id"]: r for r in snapshot["repos"]}
        for key, other in (("downloads", "likes"), ("likes", "downloads")):
            ids = snapshot[key]
            self.assertEqual(len(ids), 10, key)
            figures = [(repos[i][key], repos[i][other]) for i in ids]
            self.assertEqual(figures, sorted(figures, reverse=True), key)
        for repo in snapshot["repos"]:
            self.assertTrue(repo["containers"], repo["id"])
            self.assertTrue(all(c["file"].lower().endswith(".rad") for c in repo["containers"]))
        # Every recorded listing also holds repos without a container; none is kept.
        listed = {item["id"] for url, answer in FIXTURE["answers"].items() if isinstance(answer, list)
                  for item in answer}
        no_rad = {item["id"] for url, answer in FIXTURE["answers"].items() if isinstance(answer, list)
                  for item in answer if not any(".rad" in s["rfilename"] for s in item["siblings"])}
        self.assertTrue(no_rad and no_rad < listed)
        self.assertFalse(no_rad & set(repos))
        # Sizes come from one blob request per listed repo.
        details = [url for url in hub.urls if "blobs=true" in url]
        self.assertEqual(sorted(details), sorted(detail_url(i) for i in set(snapshot["downloads"] + snapshot["likes"])))
        self.assertTrue(all(c["bytes"] for r in snapshot["repos"] for c in r["containers"] if not c["parts"]))

    def test_requests_are_anonymous_hub_urls_only(self):
        seen = []

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self, _limit):
                return b"[]"

        def urlopen(request, timeout):
            seen.append((request.full_url, dict(request.header_items()), timeout))
            return Response()

        with patch("discover.urllib.request.urlopen", urlopen):
            snapshot = Discovery(self.folder).snapshot()
        self.assertEqual(snapshot["repos"], [])
        self.assertEqual(len(seen), len(QUERIES))
        for url, headers, timeout in seen:
            self.assertTrue(url.startswith("https://huggingface.co/api/models?"))
            self.assertEqual({k.lower() for k in headers}, {"user-agent", "accept"})
            self.assertEqual(headers.get("User-agent"), "Brilliance-Desktop")
            self.assertEqual(timeout, discover.TIMEOUT)

    def test_rad_filter_and_split_containers(self):
        self.assertIsNone(normalize(entry("a/b", ["model.gguf", "model.rad.sha256", "README.md"])))
        hostile = ["../escape.rad", "/abs.rad", "a b.rad", "x#y.rad", "dir/../../up.rad", "<b>x</b>.rad",
                   "C:/drive.rad", "x?.rad"]
        self.assertIsNone(normalize(entry("a/b", hostile)))
        kept = normalize(entry("a/b", [*hostile, "sub/ok.rad"]))
        self.assertEqual([c["file"] for c in kept["containers"]], ["sub/ok.rad"])
        # The recorded DeepSeek repo: 26 parts with SHA256SUMS, and a sidecar .rad beside them.
        split = FIXTURE["deepseek_split_detail"]
        found = normalize(split)
        main = next(c for c in found["containers"] if c["parts"])
        parts = [s for s in split["siblings"] if ".rad.part-" in s["rfilename"]]
        self.assertEqual(main["file"], "deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad")
        self.assertEqual((main["parts"], main["joinable"]), (26, True))
        self.assertEqual(main["bytes"], sum(s["size"] for s in parts))
        # The fetcher refuses a part set without SHA256SUMS or with a gap: so does Discover.
        names = [s["rfilename"] for s in split["siblings"]]
        no_sums = containers([n for n in names if n != "SHA256SUMS"])
        gap = containers([n for n in names if not n.endswith(".part-07")])
        for listing in (no_sums, gap):
            self.assertFalse(next(c for c in listing if c["parts"])["joinable"])
        # A part with no size leaves the total unknown rather than short.
        self.assertIsNone(next(c for c in containers(names, {}) if c["parts"])["bytes"])

    def test_untrusted_fields_are_validated_and_capped(self):
        raw = entry("good/repo", ["m.rad"], downloads=10**15, likes=-4,
                    tags=["radiance", "<img src=x onerror=alert(1)>", "base_model:Qwen/Qwen4-35B-A3B", "x" * 200,
                          *[f"t{i}" for i in range(100)]], lastModified="<script>", sha="not-a-sha")
        raw["siblings"] = [{"rfilename": "m.rad", "size": "12"}, *({"rfilename": f"f{i}.bin"} for i in range(6000))]
        item = normalize(raw)
        self.assertEqual((item["downloads"], item["likes"]), (discover.COUNT_CAP, 0))
        self.assertIsNone(item["modified"])
        self.assertIsNone(item["sha"])
        self.assertNotIn("<img src=x onerror=alert(1)>", item["tags"])
        self.assertLessEqual(len(item["tags"]), 64)
        self.assertTrue(all(len(tag) <= 100 for tag in item["tags"]))
        self.assertIsNone(item["containers"][0]["bytes"])
        for bad in ("<b>x</b>/repo", "owner/../x", "a/b/c", "", None, "x" * 300 + "/y"):
            self.assertIsNone(normalize(entry(bad, ["m.rad"])) if bad is not None else normalize({"id": None}))
        self.assertIsNone(normalize(entry("a/b", ["m.rad"], private=True)))
        self.assertIsNone(normalize(entry("a/b", ["m.rad"], disabled=True)))
        self.assertIsNone(normalize("not a dict"))
        many = [entry(f"o/r{i}", ["m.rad"], downloads=i) for i in range(150)]
        hub = Hub({url: many for url in map(listing_url, QUERIES)})
        snapshot = Discovery(self.folder, fetch=hub).snapshot()
        # Only the first LIMIT (100) entries of an answer are read, whatever the Hub sends.
        self.assertEqual(snapshot["downloads"][0], "o/r99")
        self.assertLessEqual(len(hub.urls), MAX_CALLS)

    def test_cache_ttl_refresh_floor_and_tampered_cache(self):
        clock = Clock()
        hub = Hub()
        discovery = Discovery(self.folder, fetch=hub, clock=clock)
        first = discovery.snapshot()
        calls = len(hub.urls)
        clock.now += TTL - 1
        self.assertEqual(discovery.snapshot()["fetched"], first["fetched"])
        self.assertEqual(len(hub.urls), calls)
        # Refresh asks again, but not within REFRESH_FLOOR seconds of the last answer.
        clock.now = first["fetched"] + REFRESH_FLOOR - 1
        discovery.snapshot(force=True)
        self.assertEqual(len(hub.urls), calls)
        clock.now = first["fetched"] + REFRESH_FLOOR + 1
        self.assertGreater(discovery.snapshot(force=True)["fetched"], first["fetched"])
        self.assertEqual(len(hub.urls), 2 * calls)
        clock.now += TTL + 1
        discovery.snapshot()
        self.assertEqual(len(hub.urls), 3 * calls)
        # A cache edited on disk is checked like a Hub answer.
        cached = json.loads(discovery.path.read_text(encoding="utf-8"))
        victim = cached["downloads"][0]
        for repo in cached["repos"]:
            if repo["id"] == victim:
                repo["containers"][0]["file"] = "../../evil.rad"
        discovery.path.write_text(json.dumps(cached), encoding="utf-8")
        loaded = discovery.load()
        self.assertNotIn(victim, loaded["downloads"])
        self.assertNotIn(victim, {r["id"] for r in loaded["repos"]})
        discovery.path.write_text("{not json", encoding="utf-8")
        self.assertIsNone(discovery.load())
        before = len(hub.urls)
        self.assertIsNone(discovery.snapshot()["error"])
        self.assertGreater(len(hub.urls), before)

    def test_offline_and_partial_answers(self):
        clock = Clock()
        offline = Hub(fail=True)
        discovery = Discovery(self.folder, fetch=offline, clock=clock)
        empty = discovery.snapshot()
        self.assertEqual((empty["repos"], empty["downloads"], empty["likes"]), ([], [], []))
        self.assertIn("Couldn't reach Hugging Face", empty["error"])
        self.assertEqual(len(offline.urls), len(QUERIES))
        self.assertFalse(discovery.path.exists())
        # Online once, then offline after the TTL: the saved lists stay, marked stale.
        discovery.fetch = Hub()
        good = discovery.snapshot()
        clock.now += TTL + 1
        discovery.fetch = Hub(fail=True)
        stale = discovery.snapshot()
        self.assertTrue(stale["stale"])
        self.assertIn("Couldn't reach Hugging Face", stale["error"])
        self.assertEqual(stale["downloads"], good["downloads"])
        # Some listings and size requests failing still give lists, flagged as partial.
        answers = dict(FIXTURE["answers"])
        del answers[listing_url(QUERIES[0])]
        for url in [u for u in answers if "blobs=true" in u][:3]:
            del answers[url]
        clock.now += TTL + 1
        discovery.fetch = Hub(answers)
        partial = discovery.snapshot()
        self.assertIsNone(partial["error"])
        self.assertTrue(partial["partial"])
        self.assertEqual(len(partial["downloads"]), 10)
        # An unexpected exception in a request is a failed request, not a broken page.
        clock.now += TTL + 1
        discovery.fetch = lambda _url: (_ for _ in ()).throw(RuntimeError("boom"))
        self.assertTrue(discovery.snapshot()["error"])


class BadgeTests(unittest.TestCase):
    def test_rank_all_exact_files_and_gate_remote_downloads(self):
        repo = "keptn/muse-glimmer-1.5-30b-ktq"
        files = ["h650.rad", "m500.rad", "m555.rad"]
        profiles = [profile(name, repo, name, tp, recommended=i > 0)
                    for i, (name, tp) in enumerate(zip(files, (2, 1, 2)))]
        row = normalize(entry(repo, files, sizes=dict.fromkeys(files, 25 * GIB)))
        for cards, expected in [(1, "m500.rad"), (2, "m555.rad")]:
            got = describe(row, profiles, PLUGINS, CARDS[:cards])
            self.assertEqual((got["file"], got["action"]["profile"]), (expected, expected))
        row["gated"] = True
        got = describe(row, profiles, PLUGINS, CARDS)
        self.assertIsNone(got["action"]["mode"])
        self.assertIn("gated", got["action"]["reason"])
        profiles[0]["entries"][0]["detected"] = "D:/h650.rad"
        self.assertTrue(describe(row, profiles, PLUGINS, CARDS)["action"]["detected"])

    def test_checkout_catalog_fit_and_capabilities(self):
        import catalog
        win = Path(__file__).resolve().parents[1]
        self.assertIn("nemosand", discover.shipped_plugins(win))
        self.assertEqual(family("ornith-1.5-35b-a3b-w4a8")["key"], "ornith-1.5")
        with tempfile.TemporaryDirectory() as user:
            cat = catalog.Catalog(win, Path(user))
            rows = {p["profile"]: p for p in cat.list(budget=None, reading="unavailable")["profiles"]}
        for name, row in rows.items():
            if name.endswith("-16g"):
                self.assertGreater(row["download_gib"] or 0, 0, name)
        for name in ("flux3-klein-1card", "krea2-turbo-1card", "ideogram-46-dev-iq8r-v4-1card"):
            self.assertEqual(rows[name]["entries"][0]["capability"], "Images")
            if not name.startswith("ideogram"):
                self.assertFalse(rows[name]["downloads"])
        self.assertEqual(rows["muse-glimmer-1.5-30b-ktq-2card"]["family"],
                         rows["muse-glimmer-1.5-30b-ktq-2card-m555"]["family"])
        for cards in (1, 2):
            item = rows[f"muse-glimmer-1.5-30b-ktq-{cards}card-m595"]
            self.assertEqual(item["family"], rows["muse-glimmer-1.5-30b-ktq-2card"]["family"])
            self.assertEqual(item["entries"][0]["capability"],
                             rows["muse-glimmer-1.5-30b-ktq-2card-m555"]["entries"][0]["capability"])
        for path in (win / "profiles").rglob("*.yaml"):
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if line.lstrip().startswith("expert-profile:"):
                    recording = catalog.scalar(line.split(":", 1)[1])
                    self.assertTrue((path.parent / recording).is_file(), str(path))
        item = rows["flashnext-2card-512k"]
        self.assertEqual((item["host_pool_mib"], item["prefix_cache_mib"]), (18432, 8192))
        item.update(pin_room=12 * GIB, pin_ranks=2)
        self.assertIn("13312 MiB", discover.profile_fit(item, CARDS)["reason"])


    def test_fit_rule(self):
        self.assertEqual(fit(None, CARDS)["state"], "unknown")
        self.assertEqual(fit(10 * GIB, [])["state"], "unknown")
        self.assertEqual(fit(10 * GIB, [{"bus": 33, "bytes": 512 << 20, "integrated": True}])["state"], "unknown")
        # An integrated GPU that reserves exactly 2 GiB is listed as not integrated; it still isn't a card.
        igpu = {"bus": 33, "bytes": 2 * GIB, "integrated": False}
        self.assertEqual(fit(10 * GIB, [igpu])["state"], "unknown")
        self.assertEqual((fit(40 * GIB, CARDS + [igpu])["cards"], fit(40 * GIB, CARDS + [igpu])["vram_bytes"]), (4, 128 * GIB))
        one = fit(20 * GIB, CARDS)
        self.assertEqual((one["state"], one["cards_needed"]), ("fits", 1))
        self.assertEqual(one["need_bytes"], int(20 * GIB * 1.1) + 2 * GIB)
        two = fit(40 * GIB, CARDS)
        self.assertEqual((two["state"], two["cards_needed"]), ("fits", 2))
        short = fit(277 * GIB, CARDS)
        self.assertEqual((short["state"], short["vram_bytes"]), ("short", 128 * GIB))
        self.assertGreater(short["cards_needed"], 4)
        self.assertEqual(fit(40 * GIB, CARDS[:1])["state"], "short")

    def test_family_from_names_and_tags(self):
        cases = {"qwen4-35b-a3b-iq4r-v4.rad": "qwen4-35b", "qwen3.8-next-flash-iqr-v4": "flashnext",
                 "swift1.5-qwen3.8-next-flash-fp8": "flashnext", "qwen3.8-27b-iq2r-v4": "qwen27",
                 "gemma4-31b-a4": "gemma4", "deepseek-v4.1-flash": "deepseek41", "hy4-flash-exl3": "hy4",
                 "ling-3.0-flash-sante-w4a8": "ling", "inkling-2-mini": "inkling2", "embeddinggemma-2": "embeddinggemma",
                 "nemotron-3.5-bolt-74b": "nemotron",
                 "nemotron-labs-cascade-3-30b-a3b-radiance-iq6r": "nemotron-cascade", "nmcasc-iq4r-v4.rad": "nemotron-cascade",
                 "cascade-3-30b-a3b-rad-iq4r-v4": "nemotron-cascade", "hc-cascade-v4.0-qwen4-35b-a3b": "qwen4-35b",
                 "cyber-frost-35b-iq8r": None}
        for text, key in cases.items():
            with self.subTest(text=text):
                found = family(text)
                self.assertEqual(found and found["key"], key)
        tagged = normalize(entry("x/cyber-frost-35b", ["cyber-frost.rad"], tags=["base_model:Qwen/Qwen4-35B-A3B"]))
        self.assertEqual(discover.repo_family(tagged)["key"], "qwen4-35b")

    def test_hy41_does_not_borrow_a_hy4_drafter(self):
        old = profile("hy4-4card-m410", "x/hy4-flash", "hy4-flash-exl3.rad", tp=4)
        for name in ("hy4.1-flash-int4", "hy41-flash", "hunyuan-4.1-flash"):
            repo = normalize(entry("x/" + name, ["model.rad"], sizes={"model.rad": 80 * GIB}))
            row = describe(repo, [old], {"hyv4flash"}, CARDS)
            self.assertEqual((row["family"], row["architecture"]), ("Hy4.1 Flash", "supported"))
            self.assertIsNone(row["action"]["mode"])

    def test_hy41_ktq_requires_its_own_plugin_and_preset(self):
        native = profile("hy41-2card", "x/hy4.1-flash-int4", "hy41-flash-int4.rad", tp=2)
        repo = normalize(entry("x/Hy4.1-flash-KTQ", ["hy41-flash-ktq-m350.rad"]))
        for plugins, state in [({"hyv4flash"}, "unsupported"), ({"hyv4flash_ktq"}, "supported")]:
            row = describe(repo, [native], plugins, CARDS)
            self.assertEqual((row["family"], row["architecture"]), ("Hy4.1 Flash KTQ", state))
            self.assertIsNone(row["action"]["mode"])

    def test_hy41_ktq_fit_before_download_uses_pinned_container_size(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = Path(catalog.__file__).resolve().parents[1] / "profiles/hy41-ktq-4card.yaml"
            text = path.read_text(encoding="utf-8")
            text = re.sub(r"(?m)^    model: .*", "    model: missing.rad", text)
            item = catalog.Profile(path, "KTQ", "Built-in", None).info([], root, text)
            self.assertIsNone(item["entries"][0]["detected"])
            self.assertEqual(discover.profile_fit(item, CARDS)["need_bytes"], 161565141384 - 87136961984)
            self.assertEqual(item["download_gib"], 150.47)

    def test_hy41_int4_fit_before_download_uses_pinned_container_size(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = Path(catalog.__file__).resolve().parents[1] / "profiles/hy41-4card.yaml"
            text = path.read_text(encoding="utf-8")
            text = re.sub(r"(?m)^    model: .*", "    model: missing.rad", text)
            item = catalog.Profile(path, "INT4", "Built-in", None).info([], root, text)
            self.assertIsNone(item["entries"][0]["detected"])
            self.assertEqual(discover.profile_fit(item, CARDS)["need_bytes"], 215406645248 - 126721231872)
            self.assertEqual(item["download_gib"], 200.61)

    def test_hy41_iqr_fit_before_download_uses_pinned_container_size(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = Path(catalog.__file__).resolve().parents[1] / "profiles/hy41-iqr-4card.yaml"
            text = path.read_text(encoding="utf-8")
            text = re.sub(r"(?m)^    model: .*", "    model: missing.rad", text)
            item = catalog.Profile(path, "IQR", "Built-in", None).info([], root, text)
            self.assertIsNone(item["entries"][0]["detected"])
            self.assertEqual(discover.profile_fit(item, CARDS)["need_bytes"], 164831170560 - 64680629280)
            self.assertEqual(item["download_gib"], 153.51)

    def test_disk_tables_count_toward_file_size_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "model.rad").write_bytes(bytes(200))
            profile = catalog.Profile(root / "local.yaml", "Local", "Local test", None)
            source = """# brilliance-disk-ngram: 200 118
models:
  hy41-flash-int4:
    model: model.rad
    tp: 4
    placement: all_vram
    ngram-placement: disk
"""
            item = profile.info([root], root, source)
            self.assertEqual(item["entries"][0]["detected_bytes"], 200)
            self.assertEqual(discover.profile_fit(item, CARDS)["need_bytes"], 82)
            packed = source.replace("hy41-flash-int4", "hy41-flash-ktq").replace("    ngram-placement: disk", "")
            self.assertEqual(discover.profile_fit(profile.info([root], root, packed), CARDS)["need_bytes"], 82)
            other = packed.replace("hy41-flash-ktq", "hy41-flash-int4")
            self.assertEqual(discover.profile_fit(profile.info([root], root, other), CARDS)["need_bytes"], 200)
            for change in ("201 118", "200 201", "200 200", "bad"):
                mismatch = profile.info([root], root, source.replace("200 118", change))
                self.assertEqual(discover.profile_fit(mismatch, CARDS)["need_bytes"], 200)
            ram = profile.info([root], root, source.replace("placement: disk", "placement: ram"))
            self.assertEqual(discover.profile_fit(ram, CARDS)["need_bytes"], 200)
            item["entries"][0].update(detected_bytes=200 * GIB, disk_ngram_bytes=118 * GIB)
            self.assertEqual(discover.profile_fit(item, CARDS)["state"], "fits")
            self.assertEqual(discover.profile_fit(item, CARDS[:2])["state"], "short")
            smaller = [dict(card, bytes=16 * GIB) for card in CARDS]
            self.assertEqual(discover.profile_fit(item, smaller)["state"], "short")

    def test_rows_badges_and_download_modes(self):
        rad = lambda repo, files, sizes, **kw: normalize(entry(repo, files, sizes=sizes, **kw))  # noqa: E731
        profiles = [QWEN4, QWEN4_2]
        # Exact: a shipped profile fetches this repo and file.
        exact = describe(rad("davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2", ["qwen4-35b-a3b-iq4r-v4-df2.rad"],
                             {"qwen4-35b-a3b-iq4r-v4-df2.rad": 21 * GIB}), profiles, PLUGINS, CARDS)
        self.assertEqual((exact["badge"], exact["action"]["mode"], exact["action"]["profile"]),
                         ("fits", "profile", "qwen4-35b-1card-df2"))
        # Community: same family, no profile names it; paired with a profile of no more cards than this PC has.
        community = describe(rad("someone/qwen4-35b-a3b-custom", ["qwen4-35b-custom.rad"],
                                 {"qwen4-35b-custom.rad": 40 * GIB}), profiles, PLUGINS, CARDS)
        self.assertEqual((community["badge"], community["action"]["mode"]), ("fits", "community"))
        self.assertEqual(community["action"]["profile"], "qwen4-35b-iq8r-2card")  # needs 2 cards by the rule
        one_card = describe(rad("someone/qwen4-35b-a3b-custom", ["qwen4-35b-custom.rad"],
                                {"qwen4-35b-custom.rad": 40 * GIB}), profiles, PLUGINS, CARDS[:1])
        self.assertEqual((one_card["badge"], one_card["action"]["profile"]), ("needs-more", "qwen4-35b-1card-df2"))
        # Unsupported: a family whose plugin this build lacks.
        nope = describe(rad("x/glm-5.3-flash", ["glm53.rad"], {"glm53.rad": 10 * GIB}), profiles, PLUGINS, CARDS)
        self.assertEqual((nope["badge"], nope["architecture"], nope["action"]["mode"]),
                         ("unsupported", "unsupported", None))
        self.assertIn("no architecture plugin", nope["action"]["reason"])
        # Unknown: nothing recognisable, so no guess and no download.
        unknown = describe(rad("x/mystery", ["mystery.rad"], {"mystery.rad": 5 * GIB}), profiles, PLUGINS, CARDS)
        self.assertEqual((unknown["badge"], unknown["family"], unknown["action"]["mode"]), ("unknown", None, None))
        self.assertEqual(describe(rad("x/qwen4-35b", ["q.rad"], {}), profiles, None, CARDS)["architecture"], "unknown")
        # Gated and companion-only repos are not offered.
        gated = describe(rad("x/qwen4-35b-gated", ["q.rad"], {"q.rad": GIB}, gated="manual"), profiles, PLUGINS, CARDS)
        self.assertIn("gated", gated["action"]["reason"])
        drafter = describe(rad("x/qwen4-35b-drafter", ["qwen4-35b-dflash-drafter.rad"], {}), profiles, PLUGINS, CARDS)
        self.assertIn("drafter or sidecar", drafter["action"]["reason"])
        # A ladder shows the largest file that fits on the fewest cards, and a sidecar is never the shown file.
        ladder = describe(rad("x/qwen4-35b-ladder", ["a.rad", "b.rad", "c-sidecar.rad"],
                              {"a.rad": 10 * GIB, "b.rad": 60 * GIB, "c-sidecar.rad": GIB}), profiles, PLUGINS, CARDS[:2])
        self.assertEqual(ladder["file"], "a.rad")
        self.assertEqual(describe(rad("x/qwen4-35b-ladder", ["a.rad", "b.rad"], {"a.rad": 10 * GIB, "b.rad": 50 * GIB}),
                                  profiles, PLUGINS, CARDS)["file"], "a.rad")
        self.assertEqual(describe(rad("x/qwen4-35b-ladder", ["a.rad", "b.rad", "c.rad"],
                                      {"a.rad": 10 * GIB, "b.rad": 25 * GIB, "c.rad": 50 * GIB}),
                                  profiles, PLUGINS, CARDS)["file"], "b.rad")
        self.assertEqual(describe(rad("x/qwen4-35b-ladder", ["b.rad", "c.rad"], {"b.rad": 50 * GIB, "c.rad": 70 * GIB}),
                                  profiles, PLUGINS, CARDS)["file"], "b.rad")
        self.assertEqual(describe(rad("x/qwen4-35b-ladder", ["b.rad", "c.rad"], {"b.rad": 50 * GIB, "c.rad": 70 * GIB}),
                                  profiles, PLUGINS, CARDS[:1])["file"], "b.rad")  # none fits: the smallest

    def test_community_pairing_needs_the_same_model_size(self):
        gemma12 = profile("gemma4-12b-1card", "keptn/gemma4-12b-i8g", "gemma4-12b-i8g.rad", title="Gemma 4 12B")
        gemma31 = profile("gemma4-31b-1card", "keptn/gemma4-31b-a4", "gemma4-31b-a4.rad", title="Gemma 4 31B")
        repo = normalize(entry("x/gemma4-31b-heretic-a4", ["gemma4-31b-heretic-a4.rad"],
                               sizes={"gemma4-31b-heretic-a4.rad": 20 * GIB}))
        alone = describe(repo, [gemma12], PLUGINS, CARDS)
        self.assertIsNone(alone["action"]["mode"])
        self.assertIn("for this model size", alone["action"]["reason"])
        paired = describe(repo, [gemma12, gemma31], PLUGINS, CARDS)
        self.assertEqual((paired["action"]["mode"], paired["action"]["profile"]), ("community", "gemma4-31b-1card"))

    def test_pipeline_rows_count_stages_times_tp(self):
        # flashnext-pp2tp2 is two TP2 stages (tools\serve-pipe.ps1): four GPUs, about 28 GiB of weights a card.
        repo, file = "StillDeadcode/qwen3.8-next-flash-iqr-v4", "qwen3.8-next-flash-iqr-v4.rad"
        pipe = {**profile("flashnext-pp2tp2", repo, file, tp=2, title="Qwen3.8-Flash-Next",
                          source="Built-in"), "pipeline": True, "gpus": 4}
        pipe["entries"][0]["detected_bytes"] = int(113.32 * GIB)   # on this PC: the profile's own fit applies
        row = describe(normalize(entry(repo, [file], sizes={file: int(113.32 * GIB)})), [pipe], PLUGINS, CARDS)
        self.assertEqual(row["action"]["profile"], "flashnext-pp2tp2")
        self.assertEqual((row["badge"], row["fit"]["source"], row["fit"]["cards_needed"]), ("fits", "profile", 4))
        fit4 = discover.profile_fit(pipe, CARDS)
        self.assertEqual((fit4["state"], fit4["cards_needed"]), ("fits", 4))
        two = discover.profile_fit(pipe, CARDS[:2])
        self.assertEqual((two["state"], two["reason"]), ("short", "Needs 4 GPUs (this PC has 2)."))
        # Without the catalog's gpus field (an older reply), the pipeline marker still doubles tp.
        bare = {k: v for k, v in pipe.items() if k != "gpus"}
        self.assertEqual(discover.item_gpus(bare), 4)
        self.assertEqual(discover.profile_facts(bare)["tp"], 4)
        self.assertEqual(discover.item_gpus(QWEN4_2), 2)

    def test_split_container_row_downloads_through_the_part_join(self):
        deepseek = profile("deepseek41-4card", "dad-vibes/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-rad",
                           "deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad", tp=4, title="DeepSeek-V4.1-Flash")
        deepseek["entries"][0]["placement"] = "expert_tiered"   # as the shipped profile: experts in host RAM
        split = normalize(FIXTURE["deepseek_split_detail"])
        row = describe(split, [deepseek], PLUGINS, CARDS)
        self.assertEqual((row["file"], row["parts"]), ("deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad", 26))
        self.assertEqual(row["action"]["mode"], "profile")
        # 277 GiB exceeds 4 x 32 GiB by the size rule, but the shipped four-card profile serves it.
        self.assertEqual((row["badge"], row["fit"]["source"], row["fit"]["cards_needed"]), ("fits", "profile", 4))
        self.assertEqual(describe(split, [deepseek], PLUGINS, CARDS[:2])["badge"], "needs-more")
        # The same set under a community name: offered, as the fetcher joins it (file = the joined .rad name).
        other = copy.deepcopy(FIXTURE["deepseek_split_detail"])
        other["id"] = "someone/deepseek-v4.1-flash-copy"
        row = describe(normalize(other), [deepseek], PLUGINS, CARDS)
        self.assertEqual((row["action"]["mode"], row["file"]), ("community", "deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad"))
        other["siblings"] = [s for s in other["siblings"] if s["rfilename"] != "SHA256SUMS"]
        row = describe(normalize(other), [deepseek], PLUGINS, CARDS)
        self.assertIsNone(row["action"]["mode"])
        self.assertIn("cannot be joined", row["action"]["reason"])

    def test_view_precomputes_profile_facts_once_per_profile(self):
        with tempfile.TemporaryDirectory() as scratch:
            discovery = Discovery(Path(scratch), fetch=Hub())
            snapshot = discovery.snapshot()
            self.assertGreater(len(snapshot["repos"]), 2)
            profiles = [QWEN4, QWEN4_2]
            expected = {repo["id"]: describe(repo, profiles, PLUGINS, CARDS) for repo in snapshot["repos"]}
            with patch("discover.profile_facts", wraps=discover.profile_facts) as facts:
                view = discovery.view(snapshot, profiles, PLUGINS, CARDS)
            self.assertEqual(facts.call_count, len(profiles))
            for key in ("downloads", "likes"):
                self.assertEqual(view["lists"][key], [expected[i] for i in snapshot[key] if i in expected])
            empty = {**snapshot, "repos": [], "downloads": [], "likes": []}
            with patch("discover.profile_facts", wraps=discover.profile_facts) as facts:
                self.assertEqual(discovery.view(empty, profiles, PLUGINS, CARDS)["lists"],
                                 {"downloads": [], "likes": []})
            self.assertEqual(facts.call_count, 0)


class DashboardFixture(unittest.TestCase):
    """A Dashboard over a two-profile package whose Hub requests the recorded answers serve."""

    def setUp(self):
        previous = sys.modules.pop("dashboard", None)
        if previous is not None:
            self.addCleanup(sys.modules.__setitem__, "dashboard", previous)
        else:
            self.addCleanup(sys.modules.pop, "dashboard", None)
        from dashboard import Dashboard
        scratch = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(scratch.cleanup)
        root = self.root = Path(scratch.name)
        package = root / "package"
        (package / "profiles").mkdir(parents=True)
        (package / "share/radiance/architectures").mkdir(parents=True)
        for plugin in ("qwen4exp_fp8", "gemma4"):
            (package / f"share/radiance/architectures/{plugin}.dll").touch()
        (package / "profiles/gemma4-31b-1card.yaml").write_text(
            "# brilliance-fetch: keptn/gemma4-31b-a4 " + SHA + " gemma4-31b-a4.rad\n"
            "models:\n  gemma4-31b:\n    model: D:/absent/gemma4-31b-a4.rad\n    tp: 1\n", encoding="utf-8")
        (package / "profiles/qwen4-35b-1card-df2.yaml").write_text(
            "# brilliance-fetch: davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2 " + SHA + " qwen4-35b-a3b-iq4r-v4-df2.rad\n"
            "models:\n  qwen4-35b:\n    model: D:/absent/qwen4-35b-a3b-iq4r-v4-df2.rad\n    tp: 1\n"
            "    # brilliance-fetch-draft: org/drafter " + SHA + " drafter.rad\n"
            "    draft-model: D:/absent/drafter.rad\n", encoding="utf-8")
        for patcher in (patch("dashboard.WIN", package),
                        patch("dashboard.windows_adapters", return_value=CARDS[:1]),
                        patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "store"), "XDG_CACHE_HOME": "",
                                                "LOCALAPPDATA": str(root / "local")})):
            patcher.start()
            self.addCleanup(patcher.stop)
        options = SimpleNamespace(desktop=True, user_dir=root / "user", state_dir=root / "runs", observe=None,
                                  engine_port=0, port=1, exe=None, goose=None, model_dir=[])
        self.app = Dashboard(options)
        self.addCleanup(self.app.chat.shutdown)
        self.hub = Hub()
        self.app.discovery.fetch = self.hub


class DashboardDiscoverTests(DashboardFixture):
    def test_relic_one_card_profile_pins_the_published_conversion(self):
        name = "relic-y2k-20b-iq8r-v4-1card"
        win = Path(__file__).resolve().parents[1]
        source = (win / f"profiles/{name}.yaml").read_text(encoding="utf-8")
        package = self.root / "package"
        (package / f"profiles/{name}.yaml").write_text(source.replace("D:/models/hf/", "absent/hf/"), encoding="utf-8")
        (package / "share/radiance/architectures/relicy2k.dll").touch()
        profiles = self.app.catalog_view()["profiles"]
        item = next(p for p in profiles if p["profile"] == name)
        repo = "dad-vibes/ChatY2K-IQ8R-V4-Radiance"
        file = "relic-y2k-20b-chat-iq8r-v4.rad"
        revision = "bfd2e2d36329f412dee3700325c81f053902ef8d"
        self.assertEqual((item["gpus"], item["entries"][0]["id"]), (1, "relicy2k"))
        model, = item["downloads"]
        self.assertEqual((model["kind"], model["repo"], model["file"], model["revision"]),
                         ("model", repo, file, revision))
        review = self.app.review_download(self.app.launch_options({"profile": name, "buses": "3"}))
        self.assertEqual(review["files"], [model])
        plugins = discover.shipped_plugins(package)
        self.assertIn("relicy2k", plugins)
        row = describe(normalize(entry(repo, ["other.rad", file])), profiles, plugins, CARDS[:1])
        self.assertEqual((row["file"], row["action"]["mode"], row["action"]["profile"]), (file, "profile", name))
        self.assertIsNone(describe(normalize(entry(repo, ["other.rad"])), profiles, plugins, CARDS[:1])["action"]["mode"])
        for alias in ("Relic-Y2K-20B-Chat", "ChatY2K"):
            row = describe(normalize(entry("x/" + alias, ["other.rad"])), profiles, plugins, CARDS[:1])
            self.assertEqual(row["family"], "Relic-Y2K-20B-Chat")
            self.assertIsNone(row["action"]["mode"])
            self.assertIn("local", row["action"]["reason"])
        flat = self.root / "store" / file
        flat.parent.mkdir(parents=True, exist_ok=True)
        flat.touch()
        selected = self.app.launch_options({"profile": name})[3]
        self.assertEqual(Path(selected["entries"][0]["detected"]), flat)
        local = self.root / "store" / repo / file
        local.parent.mkdir(parents=True)
        local.touch()
        selected = self.app.launch_options({"profile": name})[3]
        self.assertEqual(Path(selected["entries"][0]["detected"]), local)

    def test_nano_iq8r_profile_uses_the_pinned_download(self):
        name = "nemochonk-nano-2card"
        repo = "1337Hero/nemochonk-nano-native-radiance"
        file = "nemochonk-nano-iq8r.rad"
        revision = "a917529abc0e5ae385d600b3dcab8bd0980ad584"
        win = Path(__file__).resolve().parents[1]
        source = (win / f"profiles/{name}.yaml").read_text(encoding="utf-8")
        package = self.root / "package"
        (package / f"profiles/{name}.yaml").write_text(source.replace("D:/models/hf/", "absent/"), encoding="utf-8")
        (package / "share/radiance/architectures/mistrallarge5.dll").touch()
        profiles = self.app.catalog_view()["profiles"]
        item = next(p for p in profiles if p["profile"] == name)
        self.assertEqual((item["gpus"], item["entries"][0]["id"]), (2, "nemochonk-nano"))
        self.assertIsNone(item["entries"][0]["capability"])
        model, = item["downloads"]
        self.assertEqual((model["kind"], model["repo"], model["file"], model["revision"]),
                         ("model", repo, file, revision))
        review = self.app.review_download(self.app.launch_options({"profile": name, "buses": "3,9"}))
        self.assertEqual(review["files"], [model])
        plugins = discover.shipped_plugins(package)
        row = describe(normalize(entry(repo, ["nemochonk-nano-native.rad", file])), profiles, plugins, CARDS[:2])
        self.assertEqual((row["family"], row["file"], row["action"]["mode"], row["action"]["profile"]),
                         ("NemoChonk Nano", file, "profile", name))
        native = normalize(entry(repo, ["nemochonk-nano-native.rad"]))
        action = describe(native, profiles, plugins, CARDS[:2])["action"]
        self.assertIsNone(action["mode"])
        self.assertIn(file, action["reason"])
        other = normalize(entry("x/NemoChonk-Nano-95B", ["nano-ktq.rad"]))
        self.assertIsNone(describe(other, profiles, plugins, CARDS[:2])["action"]["mode"])
        local = self.root / "store" / repo / file
        local.parent.mkdir(parents=True)
        local.touch()
        selected = self.app.launch_options({"profile": name})[3]
        self.assertEqual(Path(selected["entries"][0]["detected"]), local)

    def test_nemochonk_profiles_only_offer_the_pinned_profiles(self):
        cases = (
            ("nemochonk-nano-ktq", 2, "NemoChonk Nano KTQ", "nemochonk_ktq",
             "keptn/nemochonk-nano-95B-a7b-preview-ktq", "65e6540f35e0cd196385f21a917ae71ea6d92256",
             "nemochonk-nano-95b-a7b-preview-ktq-v1-h385-g128-mtp2b-s98k.rad", 54690541568,
             "5ba3772fe486b935efce5634945a98013bbcac7b2f8b65cf9a4af8a81f9c8412"),
            ("nemochonk-flash", 4, "NemoChonk Flash", "mistrallarge5",
             "EuLocal-Ai/NemoChonk-Flash-422B-A24B-IQ8R-Radiance", "68675b76221ad90de109982d763fd0b489ea6e60",
             "nemochonk-flash-422b-a24b-preview-iq8r.rad", 246696266440,
             "79024f1d1b2c28d33f7f1c7f1496dceba3e5b79366f98f0444d769a775cc5d23"),
        )
        win = Path(__file__).resolve().parents[1]
        package = self.root / "package"
        for route, cards, label, arch, repo, revision, file, size, digest in cases:
            name = f"{route}-{cards}card"
            relative = f"profiles/{name}.yaml"
            source = (win / relative).read_text(encoding="utf-8")
            self.assertIn(digest, source)
            mtp_name = name + "-mtp"
            mtp_file = f"profiles/{mtp_name}.yaml"
            mtp = (win / mtp_file).read_text(encoding="utf-8")
            depth, window = (4, "adaptive") if arch == "nemochonk_ktq" else (2, "fixed")
            expected = source.replace("num-speculative-tokens: 0",
                                      f"num-speculative-tokens: {depth}\n    draft-window: {window}")
            self.assertEqual(mtp.split("server:", 1)[1], expected.split("server:", 1)[1])
            self.assertIn(digest, mtp)
            (package / mtp_file).write_text(mtp.replace("D:/models/hf/", "absent/"), encoding="utf-8")
            for key, value in (("process-per-card", "false"), ("tp-wire", "exact"),
                               ("num-speculative-tokens", "0"),
                               ("mm-max-patches", "12100" if arch == "nemochonk_ktq" else "0")):
                self.assertRegex(source, rf"(?m)^ +{key}: +{value}[ \t]*(?:#.*)?$")
            (package / relative).write_text(source.replace("D:/models/hf/", "absent/"), encoding="utf-8")
            (package / f"share/radiance/architectures/{arch}.dll").touch()
            profiles = self.app.catalog_view()["profiles"]
            item = next(p for p in profiles if p["profile"] == name)
            alternate = next(p for p in profiles if p["profile"] == mtp_name)
            self.assertEqual(alternate["downloads"], item["downloads"])
            self.assertFalse(alternate["recommended"])
            self.assertEqual(alternate["gpus"], cards)
            self.assertEqual((item["source"], item["recommended"], item["gpus"], item["pin_ranks"]),
                             ("Built-in", False, cards, 1))
            model, = item["entries"]
            self.assertEqual((model["id"], model["capability"]), (route, None))
            download, = item["downloads"]
            self.assertEqual((download["kind"], download["repo"], download["revision"], download["file"]),
                             ("model", repo, revision, file))
            self.assertEqual(item["download_gib"], round(size / GIB, 2))
            self.assertIn(arch, discover.shipped_plugins(win))
            plugins = discover.shipped_plugins(package)
            hub = normalize(entry(repo, ["other.rad", file], sizes={file: size}))
            row = describe(hub, profiles, plugins, CARDS[:cards])
            self.assertEqual((row["family"], row["file"], row["action"]["mode"], row["action"]["profile"]),
                             (label, file, "profile", name))
            self.assertIsNone(describe(hub, profiles, plugins - {arch}, CARDS)["action"]["mode"])
            other = normalize(entry(repo, ["other.rad"]))
            self.assertIsNone(describe(other, profiles, plugins, CARDS)["action"]["mode"])
            local = self.root / "store" / repo / file
            local.parent.mkdir(parents=True)
            local.touch()
            selected = self.app.launch_options({"profile": name})[3]
            self.assertEqual(Path(selected["entries"][0]["detected"]), local)

    def test_pruned_flash_requires_the_mesh_architecture_and_kernels(self):
        package = self.root / "package"
        name = "nemochonk-flash-pruned-4card"
        path = f"profiles/{name}.yaml"
        source = (Path(__file__).resolve().parents[1] / path).read_text(encoding="utf-8")
        (package / path).write_text(source.replace("D:/models/hf/", "absent/"), encoding="utf-8")
        profiles = self.app.catalog_view()["profiles"]
        hub = normalize(entry("gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD",
                              ["nemochonk-flash-422b-iq3r-s-pruned.rad"]))
        (package / "share/radiance/architectures/mistrallarge5.dll").touch()
        mesh = package / "share/radiance-mesh"
        for file in ("architectures/mistrallarge5.dll", "kernels/libr4d_mesh.dll"):
            row = describe(hub, profiles, discover.shipped_plugins(package), CARDS)
            self.assertIsNone(row["action"]["mode"])
            self.assertIn("mesh", row["action"]["reason"])
            (mesh / file).parent.mkdir(parents=True)
            (mesh / file).touch()
        row = describe(hub, profiles, discover.shipped_plugins(package), CARDS)
        self.assertEqual((row["action"]["mode"], row["action"]["profile"]), ("profile", name))

    def test_mesh_drafter_and_pruned_gptq_need_both_dlls(self):
        package = self.root / "package"
        for name in ("nemochonk-nano-iq2r-xl-df2-1card", "nemochonk-nano-iq2r-xl-df2-2card",
                     "nemochonk-flash-pruned-iq3r-gptq-4card"):
            path = f"profiles/{name}.yaml"
            src = (Path(__file__).resolve().parents[1] / path).read_text(encoding="utf-8")
            (package / path).write_text(src.replace("D:/models/hf/", "absent/"), encoding="utf-8")
            profiles = [p for p in self.app.catalog_view()["profiles"] if p["profile"] == name]
            model = profiles[0]["downloads"][0]
            hub = normalize(entry(model["repo"], [model["file"]]))
            missing = describe(hub, profiles, {"mistrallarge5"}, CARDS)
            self.assertIn("mesh", missing["action"]["reason"])
            self.assertIsNone(missing["action"]["mode"])
            ready = describe(hub, profiles, {"radiance-mesh"}, CARDS)
            self.assertEqual(ready["action"]["profile"], name)

    def test_archived_source_needs_a_local_copy(self):
        note = "Not downloadable: the source repository is archived. Use a local copy."
        for name in ("gemma4-12b-1card", "gemma4-31b-1card"):
            with self.subTest(profile=name):
                source = (Path(__file__).resolve().parents[1] / f"profiles/{name}.yaml").read_text(encoding="utf-8")
                profile_path = self.root / f"package/profiles/{name}.yaml"
                profile_path.write_text(source.replace("D:/models/hf/", "absent/"), encoding="utf-8")
                profiles = self.app.catalog_view()["profiles"]
                item = next(item for item in profiles if item["profile"] == name)
                self.assertIsNone(item["entries"][0]["detected"])
                model = item["downloads"][0]
                self.assertEqual(model["unavailable"], note)
                repo = normalize(entry(model["repo"], [model["file"]]))
                action = describe(repo, profiles, PLUGINS, CARDS)["action"]
                self.assertIsNone(action["mode"])
                self.assertTrue(action["unavailable"])
                self.assertEqual(action["reason"], note)
                body = {"profile": name}
                with patch.object(self.app, "download_sizes") as sizes, self.assertRaises(ValueError) as error:
                    self.app.review_download(self.app.launch_options(body), resolve_sizes=True)
                self.assertEqual(str(error.exception), note)
                sizes.assert_not_called()

                local = self.root / "store" / model["repo"] / model["file"]
                local.parent.mkdir(parents=True)
                local.touch()
                action = describe(repo, self.app.catalog_view()["profiles"], PLUGINS, CARDS)["action"]
                self.assertEqual((action["mode"], action["profile"], action["detected"]), ("profile", name, True))
                with patch.object(self.app, "stage", "idle"), patch.object(self.app, "launch") as launcher:
                    self.app.start(body)
                    self.app.worker.join()
                    args = launcher.call_args.args[0]
                    self.assertNotIn("-Fetch", args)
                    self.assertEqual(Path(args[args.index("-Model") + 1]), local)

    def community_row(self):
        view = self.app.discover()
        rows = [row for key in ("downloads", "likes") for row in view["lists"][key]]
        return next(row for row in rows if row["action"]["mode"] == "community")

    def test_view_hidden_setting_and_no_network_before_opening(self):
        self.assertEqual(self.hub.urls, [])  # constructing the Dashboard asks nothing
        view = self.app.discover()
        self.assertFalse(view["hidden"])
        self.assertEqual(len(view["lists"]["downloads"]), 10)
        self.assertTrue((self.root / "user/dashboard/discover-cache.json").is_file())
        calls = len(self.hub.urls)
        self.app.data.set_discover_hidden(True)
        self.assertEqual(self.app.discover(), {"hidden": True})
        self.assertEqual(self.app.discover(force=True), {"hidden": True})
        self.assertEqual(len(self.hub.urls), calls)
        with self.assertRaises(ValueError):
            self.app.data.set_discover_hidden("yes")

    def test_community_download_reuses_the_review_with_server_checks(self):
        row = self.community_row()
        self.assertEqual(row["action"]["profile"], "qwen4-35b-1card-df2")
        body = {"profile": "qwen4-35b-1card-df2", "discover": {"repo": row["id"], "file": row["file"]}}
        options = self.app.launch_options(body)
        info = options[3]
        self.assertEqual(options[7], "off")  # drafting
        sha = next(r["sha"] for r in self.app.discovery.load()["repos"] if r["id"] == row["id"])
        self.assertEqual([(d["kind"], d["repo"], d["revision"], d["file"]) for d in info["downloads"]],
                         [("model", row["id"], sha, row["file"])])
        self.assertEqual(info["generated_fetch"], f"# brilliance-fetch: {row['id']} {sha} {row['file']}")
        with patch.object(self.app, "download_sizes", return_value={"files": info["downloads"], "known_bytes": 7,
                                                                      "unknown_sources": 0}):
            review = self.app.review_download(options, resolve_sizes=True)
        self.assertEqual(review["community"]["repo"], row["id"])
        # The review proof binds the discovered file: the profile's own download does not match it.
        own = self.app.review_download(self.app.launch_options({"profile": "qwen4-35b-1card-df2"}))
        self.assertNotEqual(own["confirmation"], review["confirmation"])
        with self.assertRaisesRegex(ValueError, "Review the download"):
            self.app.start(body)
        with self.assertRaisesRegex(ValueError, "details changed"):
            self.app.start({**body, "confirmation": own["confirmation"]})
        with patch.object(self.app, "launch") as launcher:
            self.app.start({**body, "confirmation": review["confirmation"]})
            self.app.worker.join()
        args = launcher.call_args.args[0]
        config = Path(args[args.index("-Profile") + 1]).read_text(encoding="utf-8")
        self.assertTrue(config.startswith(info["generated_fetch"] + "\n"))
        self.assertEqual(config.count("# brilliance-fetch:"), 1)
        self.assertEqual(args[args.index("-Draft") + 1], "off")
        self.assertIn("-Fetch", args)
        # Choices the cache doesn't hold, other profiles and odd shapes are refused.
        for bad in ({"repo": row["id"], "file": "other.rad"}, {"repo": "evil/repo", "file": row["file"]},
                    {"repo": row["id"]}, {"repo": row["id"], "file": row["file"], "extra": 1}, "x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.app.launch_options({"profile": "qwen4-35b-1card-df2", "discover": bad})
        with self.assertRaises(ValueError):
            self.app.estimate({**body, "buses": "3"})
        self.app.data.set_discover_hidden(True)
        with self.assertRaises(ValueError):
            self.app.launch_options(body)

    def test_offline_hub_keeps_models_tab_working(self):
        self.app.discovery.fetch = Hub(fail=True)
        view = self.app.discover()
        self.assertIn("Couldn't reach Hugging Face", view["error"])
        self.assertEqual(view["lists"], {"downloads": [], "likes": []})
        self.assertEqual(len(self.app.catalog.list()["profiles"]), 2)


@unittest.skipUnless(CHROME, "Headless Chromium executable not supplied")
class DiscoverBrowserTests(DashboardFixture):
    """The section at desktop width and 390 px, against the recorded Hub answers."""

    def test_discover_section_in_browser(self):
        from dashboard import Server
        state = self.root / "user/dashboard"
        state.mkdir(parents=True, exist_ok=True)
        (state / "preferences.json").write_text(json.dumps(
            {"schema": 1, "view": "models", "welcome_hidden": True, "theme": "dark", "model_scan": {},
             "discover_hidden": False}), encoding="utf-8")
        sizes = lambda files, _path: {"files": [{**f, "bytes": 21 << 30} for f in files],  # noqa: E731
                                      "known_bytes": len(files) * (21 << 30), "unknown_sources": 0}
        patcher = patch.object(self.app, "download_sizes", side_effect=sizes)
        patcher.start()
        self.addCleanup(patcher.stop)
        server = Server(0, self.app)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        script = Path(__file__).with_name("dashboard_discover_browser_test.mjs")
        call = subprocess.run(["node", str(script), CHROME, f"http://127.0.0.1:{server.server_port}/",
                               str(self.root / "browser")], capture_output=True, text=True, encoding="utf-8",
                              timeout=180, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        print(call.stderr, file=sys.stderr)
        self.assertEqual(call.returncode, 0, call.stdout + call.stderr)
        report = json.loads(call.stdout.strip().splitlines()[-1])
        self.assertEqual(len(report["results"]), 9, report)
        self.assertTrue(report["screenshot_390"] and report["screenshot_1220"])
        # Nothing was downloaded or started, and the Hub was asked only through Discover.
        self.assertEqual(self.app.stage, "idle")
        self.assertFalse((self.root / "store").exists())
        self.assertTrue(self.hub.urls)
        self.assertTrue(all(url.startswith("https://huggingface.co/api/models") for url in self.hub.urls))


if __name__ == "__main__":
    unittest.main()
