"""Desktop profile and settings selection (the B2 audit): fit hints for profiles made for smaller cards
and for profiles with no known size, one profile per shared model file for Local files,
pipeline profiles, the GPU count, and each profile's remembered load settings.
Host only: no GPU, no network, no radiance process."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from catalog import Catalog  # noqa: E402
from dashboard import Dashboard, Handler  # noqa: E402
from profile_fit import GIB, best_profile, profile_fit  # noqa: E402
from user_data import UserData  # noqa: E402

R9700 = {"bus": 3, "name": "AMD Radeon AI PRO R9700", "bytes": int(31.86 * GIB), "integrated": False}
RX9060 = {"bus": 3, "name": "AMD Radeon RX 9060 XT", "bytes": 16 * GIB, "integrated": False}
RX7600 = {"bus": 3, "name": "AMD Radeon RX 7600", "bytes": 8 * GIB, "integrated": False}
SHA = "a" * 40
FILE = "qwen4-35b-a3b-iq4r-v4-df2.rad"
REPO = "davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2"


def connected_engine(options, win, user=None):
    """Inert fixture roots stand in for a connected engine; production validation stays strict."""
    root = Path(win)
    (root / "bin").mkdir(exist_ok=True)
    (root / "bin/radiance.exe").touch()
    return {"connected": True, "root": str(root),
            "exe": str(getattr(options, "exe", None) or root / "bin/radiance.exe"),
            "selection": None, "installation": str(root), "source": "packaged", "reason": "", "detail": ""}


def profile_text(name, tp=1, extra="", memory="", head=""):
    return (f"{head}# brilliance-fetch: {REPO} {SHA} {FILE}\n{memory}"
            f"models:\n  {name}:\n    model: D:/absent/{FILE}\n    tp: {tp}\n{extra}")


FULL = profile_text("qwen4-35b-a3b", extra="    max-num-seqs: 4\n    max-model-len: 200000\n")
SMALL = profile_text("qwen4-35b-a3b", memory="memory:\n  # for 16 GB cards\n  gpu-memory-mib: 14336\n",
                     extra="    max-num-seqs: 2\n    placement: expert_tiered\n    host-pool-mib: 10240\n")
PIPE = profile_text("qwen4-35b-a3b", tp=2, head="# brilliance-env: RADIANCE_PIPE_REQUIRED=1,RADIANCE_PIPE_CUT=24\n")


def entry(profile, tp=1, download_gib=None, placement=None, host_bytes=None, cap=None, detected_bytes=None,
          recommended=True, source="Built-in", pipeline=False):
    return {"profile": profile, "title": profile, "source": source, "recommended": recommended,
            "download_gib": download_gib, "host_bytes": host_bytes, "gpu_memory_mib": cap, "pipeline": pipeline,
            "downloads": [{"kind": "model", "repo": REPO, "file": FILE, "url": "https://huggingface.co/x"}],
            "entries": [{"id": "qwen4-35b-a3b", "capability": None, "configured": f"D:/absent/{FILE}",
                         "detected": None, "detected_bytes": detected_bytes, "placement": placement,
                         "defaults": {"tp": str(tp)}}]}


DF2 = entry("qwen4-35b-1card-df2", download_gib=39.85)
G16 = entry("qwen4-35b-1card-16g", download_gib=39.85, placement="expert_tiered", host_bytes=25 * GIB, cap=14336)


class FitTests(unittest.TestCase):
    def test_gpu_cap_needs_a_card_that_large(self):
        short = profile_fit(G16, [RX7600], 64 * GIB)
        self.assertEqual(short["state"], "short")
        self.assertIn("up to 14 GiB per card on 8 GiB cards", short["reason"])
        self.assertEqual(profile_fit(G16, [RX9060], 64 * GIB)["state"], "fits")
        larger = profile_fit(G16, [R9700], 64 * GIB)
        self.assertEqual(larger["state"], "fits")
        self.assertIn("Made for smaller cards", larger["reason"])
        self.assertNotIn("Made for smaller cards", profile_fit(G16, [RX9060], 64 * GIB)["reason"])

    def test_no_size_is_unknown_and_a_detected_file_counts(self):
        mtp = entry("qwen4-35b-1card-mtp", recommended=False)
        unknown = profile_fit(mtp, [RX7600])
        self.assertEqual((unknown["state"], unknown["reason"]), ("unknown", "Download size unknown."))
        found = entry("qwen4-35b-1card-mtp", recommended=False, detected_bytes=int(39.85 * GIB))
        self.assertEqual(profile_fit(found, [RX7600])["state"], "short")
        self.assertEqual(profile_fit(found, [R9700])["state"], "fits")
        # The card count still decides first.
        self.assertEqual(profile_fit(entry("x-4card", tp=4), [R9700])["state"], "short")

    def test_a_pipeline_profile_counts_stages_times_tp(self):
        # PP2xTP2: two TP2 stages on four cards, so the weights split four ways (113.32 / 4 = 28.3 GiB a card).
        pipe = entry("flashnext-pp2tp2", tp=2, download_gib=113.32, source="Built-in", pipeline=True)
        four = [{**R9700, "bus": bus} for bus in (3, 6, 9, 32)]
        fit = profile_fit(pipe, four)
        self.assertEqual((fit["state"], fit["cards_needed"]), ("fits", 4))
        short = profile_fit(pipe, four[:2])
        self.assertEqual((short["state"], short["reason"]), ("short", "Needs 4 GPUs (this PC has 2)."))
        # The same file as one TP2 server would need about 57 GiB a card: the old reading of a pipeline row.
        self.assertIn("57 GiB of weights per card", profile_fit({**pipe, "pipeline": False}, four)["reason"])


class SharedFileTests(unittest.TestCase):
    def test_inkling_full_download_looks_small_enough_but_needs_the_capped_layout(self):
        full = entry("inkling2-mini-iqr-v4-1card", download_gib=14.43)
        small = entry("inkling2-mini-iqr-v4-1card-16g", download_gib=14.43, placement="expert_tiered",
                      host_bytes=16 * GIB, cap=14336, recommended=False)
        for entries in ([full, small], [small, full]):
            self.assertIs(best_profile(entries, [RX9060], 32 * GIB), small)
            self.assertIs(best_profile(entries, [R9700], 32 * GIB), full)

    def test_the_layout_that_suits_the_card(self):
        for cards, wanted in (([R9700], "qwen4-35b-1card-df2"), ([RX9060], "qwen4-35b-1card-16g")):
            with self.subTest(card=cards[0]["name"]):
                # Name order puts -16g first; the ranking must not depend on it.
                self.assertEqual(best_profile([G16, DF2], cards, 64 * GIB)["profile"], wanted)
                self.assertEqual(best_profile([DF2, G16], cards, 64 * GIB)["profile"], wanted)
        # Neither fits an 8 GB card: the pick is still the same whatever the order.
        self.assertEqual(best_profile([G16, DF2], [RX7600])["profile"], best_profile([DF2, G16], [RX7600])["profile"])

    def test_pipeline_and_unrecommended_rank_last(self):
        pipe = entry("qwen4-pp2tp2", tp=2, download_gib=39.85, source="Built-in", pipeline=True)
        other = entry("qwen4-35b-1card-df2-fixed", download_gib=39.85, recommended=False)
        cards = [R9700, {**R9700, "bus": 9}]
        self.assertEqual(best_profile([pipe, other, DF2], cards, 64 * GIB)["profile"], "qwen4-35b-1card-df2")
        self.assertEqual(best_profile([pipe, other], cards, 64 * GIB)["profile"], "qwen4-35b-1card-df2-fixed")
        self.assertIsNone(best_profile([], cards))


@contextmanager
def package(profiles):
    with tempfile.TemporaryDirectory(dir=os.environ.get("RAD_TEST_TMPDIR")) as scratch:
        root = Path(scratch)
        win = root / "package"
        (win / "profiles").mkdir(parents=True)
        (win / "libexec/brilliance").mkdir(parents=True)
        for name, text in profiles.items():
            (win / f"profiles/{name}.yaml").write_text(text, encoding="utf-8")
        (win / "libexec/brilliance/recommended.json").write_text(json.dumps({"recommended": [
            {"profile": "qwen4-35b-1card-df2", "family": "Qwen4-35B-A3B", "download_gib": 39.85},
            {"profile": "qwen4-35b-1card-16g", "family": "Qwen4-35B-A3B, 16 GB cards", "download_gib": 39.85}]}),
            encoding="utf-8")
        yield root, win


class CatalogTests(unittest.TestCase):
    def test_display_is_installation_data_and_never_overrides_launch_or_recommendation(self):
        name = "qwen4-35b-1card-16g"
        display = {"canonical": "sample-memory", "label": "Sample · RAM", "model": "Sample",
                   "quant": "IQ4R", "hardware": "1 × 16 GB", "features": ["Drafting"], "budget_mib": 14336,
                   "context": None, "slots": 2, "offload": "pinned", "cache": "dynamic",
                   "family": "sample", "credit": "Example"}
        with package({name: SMALL, "broken": FULL, "older": FULL}) as (root, win):
            custom = root / "user/profiles"
            custom.mkdir(parents=True)
            (custom / f"{name}.yaml").write_text(FULL, encoding="utf-8")
            rows = {name: {"display": {**display, "profile": "spoofed", "entries": [], "recommended": False}},
                    "broken": {"display": {**display, "cache": "sometimes"}}, "older": {}}
            (win / "profiles/catalog.json").write_text(json.dumps({
                "schema": 1, "version": "3.0", "recommended": [{"profile": name}], "profiles": rows
            }), encoding="utf-8")
            with patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "store")}):
                view = Catalog(win, root / "user", checkout=False).list()
            items = {item["profile"]: item for item in view["profiles"]}
            self.assertEqual(set(items), {name, "custom/" + name, "broken", "older"})
            self.assertEqual(items[name]["display"], display)
            self.assertTrue(items[name]["recommended"])
            self.assertEqual(items[name]["entries"][0]["defaults"]["max-num-seqs"], "2")
            for key in ("custom/" + name, "broken", "older"):
                self.assertNotIn("display", items[key])

    def test_source_alias_and_old_name_keep_the_custom_default(self):
        from engine import profile_index
        name = "qwen4-35b-1card-16g"
        description = profile_index.describe(name)
        self.assertIsNotNone(description)
        alias = description["canonical"]
        with package({name: SMALL}) as (root, win):
            user = root / "user"
            custom = user / "profiles"
            custom.mkdir(parents=True)
            with patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "store")}):
                view = Catalog(win, user, checkout=True).list()
                self.assertEqual(view["profiles"][0]["display"]["canonical"], alias)
                for setting, override in ((alias, name), (name, alias)):
                    (user / "settings.json").write_text(json.dumps({"profile_default": setting}), encoding="utf-8")
                    path = custom / f"{override}.yaml"
                    path.write_text(FULL, encoding="utf-8")
                    view = Catalog(win, user, checkout=True).list()
                    self.assertEqual(view["default_profile"], "custom/" + override)
                    self.assertEqual(len(view["profiles"]), 2)
                    path.unlink()

    def test_catalog_passes_on_the_note_about_the_model_file(self):
        name = "nemotron-cascade-3-30b-iq6r-1card"
        shipped = (Path(__file__).resolve().parents[1] / f"profiles/{name}.yaml").read_text(encoding="utf-8")
        with package({"qwen4-35b-1card-df2": FULL, name: shipped,
                      "bad": FULL.replace("models:", "# brilliance-note: http://example.com/x Text\nmodels:", 1)}) as (root, win):
            with patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "store")}):
                items = {item["profile"]: item for item in Catalog(win, root / "user").list()["profiles"]}
        self.assertEqual(items[name]["note"], {
            "url": "https://huggingface.co/kr4ckhe4d/Nemotron-Labs-Cascade-3-30B-A3B-Radiance-IQ6R",
            "text": "cascade3-iq6r.rad was calibrated on chats from HuggingFaceH4/no_robots (CC-BY-NC-4.0), "
                    "as its model card says."})
        self.assertEqual(items[name]["title"], "Nemotron Cascade 3 30B IQ6R")
        self.assertIsNone(items["qwen4-35b-1card-df2"]["note"])
        self.assertIsNone(items["bad"]["note"])  # only a Hugging Face link is shown
        page = (Path(__file__).resolve().parents[1] / "dashboard/index.html").read_text(encoding="utf-8")
        script = (Path(__file__).resolve().parents[1] / "dashboard/dashboard.js").read_text(encoding="utf-8")
        for node in ("profile-note", "download-note"):
            self.assertIn(f'id="{node}"', page)
            self.assertIn(f'showNote($("{node}")', script)

    def test_catalog_reads_the_gpu_cap_and_pipeline_marker(self):
        with package({"qwen4-35b-1card-df2": FULL, "qwen4-35b-1card-16g": SMALL,
                      "qwen4-35b-pp2tp2": PIPE,
                      "mixed-case": PIPE.replace("RADIANCE_PIPE_REQUIRED", "radiance_pipe_required"),
                      "disabled": PIPE + "# brilliance-env: RADIANCE_PIPE_REQUIRED=0\n"}) as (root, win):
            with patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "store")}):
                items = {item["profile"]: item for item in Catalog(win, root / "user").list()["profiles"]}
        self.assertEqual(items["qwen4-35b-1card-16g"]["gpu_memory_mib"], 14336)
        self.assertIsNone(items["qwen4-35b-1card-df2"]["gpu_memory_mib"])
        self.assertTrue(items["qwen4-35b-pp2tp2"]["pipeline"])
        self.assertTrue(items["mixed-case"]["pipeline"])
        self.assertFalse(items["disabled"]["pipeline"])
        self.assertFalse(items["qwen4-35b-1card-df2"]["pipeline"])
        # Two TP2 stages: four GPUs (catalog.profile_gpus); a plain profile uses its tp.
        self.assertEqual((items["qwen4-35b-pp2tp2"]["gpus"], items["qwen4-35b-1card-df2"]["gpus"]), (4, 1))


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.stack = package({"qwen4-35b-1card-df2": FULL, "qwen4-35b-1card-16g": SMALL,
                              "qwen4-35b-pp2tp2": PIPE})
        self.root, self.win = self.stack.__enter__()
        self.addCleanup(self.stack.__exit__, None, None, None)
        self.model = self.root / "store" / REPO / FILE
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b"RAD0" + b"\0" * 64)
        self.adapters = [R9700]
        for patcher in (patch("dashboard.WIN", self.win),
                        patch("desktop_engine.resolve_engine", connected_engine),
                        patch("dashboard.windows_adapters", side_effect=lambda: self.adapters),
                        patch("dashboard.host_memory", return_value={"total": 64 * GIB, "available": 40 * GIB}),
                        patch("dashboard.check_engine_port", lambda port: None),
                        patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(self.root / "store"), "XDG_CACHE_HOME": "",
                                                "LOCALAPPDATA": str(self.root / "local")})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.opts = SimpleNamespace(desktop=True, user_dir=self.root / "user", state_dir=self.root / "runs",
                                    observe=None, engine_port=18338, port=1, exe=None,
                                    upi="missing-upi.exe", model_dir=[])
        self.app = Dashboard(self.opts)
        self.addCleanup(self.app.chat.shutdown)
        self.launched = []
        patcher = patch.object(Dashboard, "launch", lambda app, args, log, download=None, first_start=None, generation=None: self.launched.append(args))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.app.model_scan.catalog = lambda: [{"name": FILE, "path": str(self.model), "bytes": 68}]

    def body(self, **changes):
        return {"profile": "qwen4-35b-1card-df2", "model_path": "", "buses": "", "context": None,
                "parallel": None, "engine_port": None, "drafting": "default", "api": False, "api_auth": "", **changes}

    def start(self, **changes):
        self.app.start(self.body(**changes))
        self.app.worker.join()
        self.app.stage, self.app.process = "idle", None

    def test_local_file_opens_the_profile_for_this_pc(self):
        view = self.app.catalog_view()
        self.assertEqual(view["local_models"][0]["profile"], "qwen4-35b-1card-df2")
        self.adapters = [RX9060]
        view = self.app.catalog_view()
        self.assertEqual(view["local_models"][0]["profile"], "qwen4-35b-1card-16g")
        self.assertEqual([item["profile"] for item in view["profiles"] if item["recommended"]],
                         ["qwen4-35b-1card-16g"])

    def test_opt_in_variants_never_replace_the_automatic_match(self):
        for suffix in ("-pinned-fixed", "-stream-fixed", "-disk", "-disk-fixed"):
            manual = dict(G16, opt_in=True, profile=G16["profile"] + suffix)
            self.assertIsNone(best_profile([manual], [RX9060]))
            self.assertIs(best_profile([manual, DF2], [RX9060]), DF2)

    def test_streaming_is_explicit_even_when_only_it_fits(self):
        pinned = "qwen4-35b-1card-16g"
        stream = pinned + "-stream"
        folder = self.win / "profiles"
        (folder / f"{pinned}.yaml").write_text(SMALL.replace("10240", "65536"), encoding="utf-8")
        (folder / f"{stream}.yaml").write_text(SMALL.replace("10240", "0"), encoding="utf-8")
        self.adapters = [RX9060]
        before = self.app.catalog_view()
        by = {item["profile"]: item for item in before["profiles"]}
        self.assertEqual(by[pinned]["fit"]["state"], "short")
        self.assertEqual(by[stream]["fit"]["state"], "fits")
        self.assertEqual(by[stream]["stream_base"], pinned)
        self.assertEqual(by[stream]["variant"], "16 GB cards · Optional expert streaming")
        self.assertFalse(by[stream]["recommended"])
        self.assertEqual(before["preferred_profiles"][FILE.casefold()], pinned)
        self.assertEqual(before["local_models"][0]["profile"], pinned)
        self.assertIsNone(best_profile([by[stream]], self.adapters))
        self.start(profile=stream, context=8192)
        args = self.launched[-1]
        config = Path(args[args.index("-Profile") + 1])
        self.assertEqual(config.name, stream + ".yaml")
        self.assertIn("host-pool-mib: 0", config.read_text(encoding="utf-8"))
        self.assertIn("Expert streaming", self.app.profile_title)
        self.assertEqual(set(self.app.catalog_view()["load_settings"]), {stream})

    def test_streaming_pairs_with_its_own_folder_and_variant(self):
        name = "deepseek41-2card-pearcenator"
        for prefix in ("", "red/"):
            path = self.win / "profiles" / prefix
            path.mkdir(exist_ok=True)
            for suffix in ("", "-stream"):
                (path / f"{name}{suffix}.yaml").write_text(
                    "# Brilliance profile: DeepSeek\n" + SMALL, encoding="utf-8")
        custom = self.root / "user/profiles"
        custom.mkdir(parents=True, exist_ok=True)
        (custom / f"{name}-stream.yaml").write_text(FULL, encoding="utf-8")
        by = {item["profile"]: item for item in self.app.catalog_view()["profiles"]}
        self.assertNotIn("stream_base", by["custom/" + name + "-stream"])
        for base in (name, "red/" + name):
            stream = by[base + "-stream"]
            self.assertEqual(stream["stream_base"], base)
            self.assertEqual(stream["family"], by[base]["family"])
            self.assertEqual(stream["variant"], by[base]["variant"] + " · Optional expert streaming")
            self.assertEqual(self.app.launch_options(self.body(profile=stream["profile"]))[1].path,
                             self.win / "profiles" / (base + "-stream.yaml"))

    def test_download_endpoints_require_verified_selection_before_planning(self):
        for route, body in (("/api/download-review", self.body()),
                            ("/api/launch", self.body(confirmation="a" * 64))):
            request = SimpleNamespace(path=route, command="POST", server=SimpleNamespace(dashboard=self.app),
                                      read_body=lambda: body)
            with self.subTest(route=route), patch.object(self.app, "launch_options") as options:
                with self.assertRaisesRegex(ValueError, "verified model"):
                    Handler.route(request)
                options.assert_not_called()

    def test_verified_review_rechecks_profile_and_receipt_before_fetch(self):
        name = self.body()["profile"]
        path = self.win / f"profiles/{name}.yaml"
        source = FULL + f"    # brilliance-fetch-draft: owner/draft {SHA} draft.rad\n    draft-model: draft.rad\n"
        path.write_bytes(source.encode())
        run = dict(case="test", date="2026-12-28", build="b" * 40, edition="server", hardware="fixture",
                   profile=name, profile_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), mode="profile",
                   provider="radiance", version="2.14.0", reader="qwen4exp_fp8", extensions=[], buses=[3],
                   ppc=False, checks=["chat"], limitations=[], result="pass")
        record = dict(name="Qwen", repo=REPO, file=FILE, source="rad", revision=SHA, bytes=None,
                      sha256=None, limitations=[], download_profile=name, runs=[run])
        registry = self.win / "libexec/brilliance/verified-models.json"
        registry.write_text(json.dumps(dict(schema=1, models=[record])), encoding="utf-8")
        body = self.body(verified_id=f"{REPO}/{FILE}@{SHA}")
        for change in ({"verified_id": "wrong"}, {"profile": "qwen4-35b-1card-16g"}):
            with self.assertRaisesRegex(ValueError, "verified download"):
                self.app.launch_options({**body, **change})
        options = self.app.launch_options(body)
        review = self.app.review_download(options)
        self.assertTrue(review["companions_only"])
        self.assertEqual([f["kind"] for f in review["files"]], ["draft"])
        confirm = dict(body, confirmation=review["confirmation"])
        for change in ({"plugin": "off"}, {"provider": "ktq"}, {"drafting": "off"}):
            with self.assertRaisesRegex(ValueError, "details changed"):
                self.app.start({**confirm, **change})
        path.write_bytes((source + "# changed\n").encode())
        with self.assertRaisesRegex(ValueError, "verified download"):
            self.app.launch_options(body)
        with self.assertRaisesRegex(ValueError, "verified download"):
            self.app.start(confirm)
        path.write_bytes(source.encode())
        registry.unlink()
        with self.assertRaisesRegex(ValueError, "verified download"):
            self.app.start(confirm)
        self.assertFalse(self.launched)
        # An ordinary local launch never needs a receipt.
        self.start(drafting="off")
        self.assertNotIn("-Fetch", self.launched[0])

    def test_16g_recommendation_preserves_unknown_pin_room_and_respects_shortages(self):
        self.adapters = [RX9060]
        for estimated, room, need, state in ((True, None, 16, "unknown"), (False, None, 16, "unknown"),
                                             (False, 0, 16, "short"), (True, None, 80, "short")):
            with self.subTest(estimated=estimated, room=room, need=need):
                full = entry("inkling2-mini-iqr-v4-1card", download_gib=14.43)
                small = entry("inkling2-mini-iqr-v4-1card-16g", placement="expert_tiered", cap=14336,
                              host_bytes=need * GIB, recommended=False)
                small.update(host_pool_mib=6144, host_estimated=estimated, pin_room=room)
                data = {"profiles": [full, small], "local_models": [{"name": FILE, "path": str(self.win / FILE)}]}
                with patch.object(self.app.catalog, "list", return_value=data):
                    view = self.app.catalog_view()
                self.assertEqual(small["fit"]["state"], state)
                if state == "unknown":
                    self.assertIn("Pin cap unknown", small["fit"]["reason"])
                expected = full if state == "short" else small
                self.assertEqual(view["local_models"][0]["profile"], expected["profile"])
                self.assertEqual(view["preferred_profiles"][FILE.casefold()], expected["profile"])
                self.assertEqual([item for item in view["profiles"] if item["recommended"]], [expected])

    def test_recommended_inkling_uses_the_same_layout_as_local_files(self):
        full = entry("inkling2-mini-iqr-v4-1card", download_gib=14.43)
        small = entry("inkling2-mini-iqr-v4-1card-16g", placement="expert_tiered", cap=14336,
                      host_bytes=16 * GIB, recommended=False)
        self.adapters = [RX9060]
        data = {"profiles": [full, small], "local_models": [{"name": FILE, "path": str(self.win / FILE)}]}
        with patch.object(self.app.catalog, "list", return_value=data):
            view = self.app.catalog_view()
        self.assertEqual(view["local_models"][0]["profile"], small["profile"])
        self.assertEqual([item for item in view["profiles"] if item["recommended"]], [small])

    def test_pipeline_profiles_and_wrong_gpu_counts_are_refused(self):
        with self.assertRaisesRegex(ValueError, r"manage\.py pipeline"):
            self.app.launch_options(self.body(profile="qwen4-35b-pp2tp2"))
        with self.assertRaisesRegex(ValueError, "runs on 1 GPU. Choose 1"):
            self.app.launch_options(self.body(buses="3,9"))
        self.assertEqual(self.app.launch_options(self.body(buses="0x03"))[4], "3")
        self.assertEqual(self.launched, [])

    def test_load_settings_are_remembered_per_profile(self):
        self.start(buses="3", context=8192, parallel=3, drafting="off")
        args = self.launched[-1]
        self.assertEqual(args[args.index("-Bus") + 1], "3")
        self.assertIn("-Draft", args)
        tuned = Path(args[args.index("-Profile") + 1]).read_text(encoding="utf-8")
        self.assertIn("    max-num-seqs: 3\n", tuned)
        self.assertIn("    max-model-len: 8192\n", tuned)
        self.start(profile="qwen4-35b-1card-16g")
        saved = self.app.catalog_view()["load_settings"]
        self.assertEqual(saved["qwen4-35b-1card-df2"],
                         {"buses": "3", "context": 8192, "parallel": 3, "drafting": "off"})
        self.assertEqual(saved["qwen4-35b-1card-16g"],
                         {"buses": "", "context": None, "parallel": None, "drafting": "default"})
        # The detected file is found again, so it isn't remembered as a chosen file; another file is.
        models = json.loads((self.root / "user/dashboard/models.json").read_text(encoding="utf-8"))
        self.assertEqual(models["selected"], {"profile": "qwen4-35b-1card-16g", "path": ""})
        other = self.root / "elsewhere" / FILE
        other.parent.mkdir()
        other.write_bytes(b"RAD0")
        self.start(model_path=str(other))
        models = json.loads((self.root / "user/dashboard/models.json").read_text(encoding="utf-8"))
        self.assertEqual(models["selected"]["path"], str(other.resolve()))
        self.assertEqual(self.app.catalog_view()["load_settings"]["qwen4-35b-1card-df2"]["context"], None)

    def test_legacy_profile_names_canonicalize_in_launch_and_start(self):
        for legacy in ("experimental/qwen4-35b-1card-df2", "experimental\\qwen4-35b-1card-df2"):
            with self.subTest(legacy=legacy):
                options = self.app.launch_options(self.body(profile=legacy))
                self.assertEqual(options[0], "qwen4-35b-1card-df2")
        self.start(profile="experimental\\qwen4-35b-1card-df2", context=4096)
        self.assertEqual(self.app.profile_name, "qwen4-35b-1card-df2")
        saved = self.app.catalog_view()["load_settings"]
        self.assertEqual(saved, {"qwen4-35b-1card-df2":
                                 {"buses": "", "context": 4096, "parallel": None, "drafting": "default"}})
        models = json.loads((self.root / "user/dashboard/models.json").read_text(encoding="utf-8"))
        self.assertEqual(models["selected"]["profile"], "qwen4-35b-1card-df2")
        self.assertEqual(models["recent"], [{"profile": "qwen4-35b-1card-df2", "path": ""}])

    def test_friendly_alias_launch_and_saved_settings_keep_one_stable_key(self):
        from engine import profile_index
        name = "qwen4-35b-1card-16g"
        alias = profile_index.describe(name)["canonical"]
        self.start(profile=alias, context=4096)
        self.assertEqual(self.app.profile_name, name)
        self.assertEqual(self.app.launch_options(self.body(profile=name))[1].path.name, name + ".yaml")
        self.assertEqual(self.app.catalog_view()["load_settings"][name]["context"], 4096)
        self.start(profile=name, context=8192)
        saved = self.app.catalog_view()["load_settings"]
        self.assertEqual(list(saved), [name])
        self.assertEqual(saved[name]["context"], 8192)
        self.assertEqual(self.app.data.load("models")["selected"]["profile"], name)

    def test_download_stores_canonicalize_and_reset_to_default(self):
        base = self.app.catalog.download_root
        chosen, older = str(self.root / "chosen store"), str(self.root / "older store")
        stores_file = self.app.stores_file
        stores_file.parent.mkdir(parents=True, exist_ok=True)
        stores_file.write_text(json.dumps({
            "schema": 1,
            "profiles": {
                "qwen4-35b-1card-df2": {"base": base, "folder": chosen},
                # Legacy spellings after the canonical key must not override it.
                "experimental/qwen4-35b-1card-df2": {"base": base, "folder": older},
                "experimental\\qwen4-35b-1card-16g": {"base": base, "folder": older},
                "experimental/hy4-2card-m300-batch2048": {"base": base, "folder": chosen},
            }}), encoding="utf-8")
        restarted = Dashboard(self.opts)
        self.addCleanup(restarted.chat.shutdown)
        self.assertEqual(set(restarted.catalog.stores), {
            "qwen4-35b-1card-df2", "qwen4-35b-1card-16g", "hy4-2card-m300-batch2048-legacy"})
        self.assertEqual(Path(restarted.catalog.store_for("qwen4-35b-1card-df2")), Path(chosen).resolve())
        self.assertEqual(Path(restarted.catalog.store_for("qwen4-35b-1card-16g")), Path(older).resolve())
        self.assertEqual(Path(restarted.catalog.store_for("hy4-2card-m300-batch2048-legacy")), Path(chosen).resolve())

        # Resetting a custom folder to default through a legacy name removes it, and it never resurfaces.
        # The default keeps the configured drive letter, including a subst drive.
        restarted.remember_store("experimental\\qwen4-35b-1card-df2", base)
        self.assertEqual(Path(restarted.catalog.store_for("qwen4-35b-1card-df2")), Path(base))
        on_disk = json.loads(stores_file.read_text(encoding="utf-8"))["profiles"]
        self.assertNotIn("qwen4-35b-1card-df2", on_disk)
        self.assertFalse(any(k.startswith("experimental") for k in on_disk))
        again = Dashboard(self.opts)
        self.addCleanup(again.chat.shutdown)
        self.assertEqual(Path(again.catalog.store_for("qwen4-35b-1card-df2")), Path(base))

        # A fresh write under a legacy name replaces any entry and persists only the canonical key.
        newer = str(self.root / "newer store")
        restarted.remember_store("experimental/qwen4-35b-1card-16g", newer)
        on_disk = json.loads(stores_file.read_text(encoding="utf-8"))["profiles"]
        self.assertEqual(on_disk.get("qwen4-35b-1card-16g"), {"base": base, "folder": newer})
        self.assertFalse(any(k.startswith("experimental") for k in on_disk))


class UserDataTests(unittest.TestCase):
    def test_legacy_profile_names_normalize_on_read_and_write(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("RAD_TEST_TMPDIR")) as scratch:
            folder = Path(scratch)
            path = folder / "models.json"
            good = lambda c: {"buses": "", "context": c, "parallel": None, "drafting": "default"}
            path.write_text(json.dumps({
                "schema": 1,
                "selected": {"profile": "experimental\\qwen4-35b-1card-df2", "path": ""},
                "recent": [{"profile": "experimental/qwen4-35b-1card-df2", "path": ""},
                           {"profile": "qwen4-35b-1card-df2", "path": ""}],
                "settings": {
                    "qwen4-35b-1card-df2": good(8192),
                    # Both legacy spellings after the canonical key must not overwrite it.
                    "experimental/qwen4-35b-1card-df2": good(1024),
                    "experimental\\qwen4-35b-1card-df2": good(2048),
                    "experimental/hy4-2card-m300-batch2048": good(4096),
                }}), encoding="utf-8")
            data = UserData(folder)
            models = data.read()["models"]
            self.assertEqual(models["selected"], {"profile": "qwen4-35b-1card-df2", "path": ""})
            self.assertEqual(models["recent"], [{"profile": "qwen4-35b-1card-df2", "path": ""}])
            self.assertEqual(data.load_settings(), {
                "qwen4-35b-1card-df2": good(8192),
                "hy4-2card-m300-batch2048-legacy": good(4096),
            })

            # New writes win over legacy entries and persist only canonical keys and profiles.
            data.remember_load({"profile": "experimental\\qwen4-35b-1card-df2", "path": "p.rad"}, good(16384))
            data.remember("models", {"profile": "experimental/legacy-only", "path": ""})
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["selected"], {"profile": "legacy-only", "path": ""})
            self.assertFalse(any(k.startswith("experimental") or "\\" in k for k in saved["settings"]))
            self.assertEqual(saved["settings"]["qwen4-35b-1card-df2"], good(16384))
            self.assertEqual(saved["recent"], [{"profile": "legacy-only", "path": ""},
                                                {"profile": "qwen4-35b-1card-df2", "path": "p.rad"},
                                                {"profile": "qwen4-35b-1card-df2", "path": ""}])
            self.assertEqual(data.load_settings()["qwen4-35b-1card-df2"], good(16384))

    def test_damaged_saved_settings_are_dropped(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("RAD_TEST_TMPDIR")) as scratch:
            data = UserData(Path(scratch))
            data.remember_load({"profile": "a", "path": ""},
                               {"buses": "3", "context": 4096, "parallel": None, "drafting": "off"})
            path = Path(scratch) / "models.json"
            value = json.loads(path.read_text(encoding="utf-8"))
            value["settings"].update({"b": {"buses": 3}, "c": {"buses": "", "context": True, "parallel": None,
                                                                "drafting": "default"},
                                      "d": {"buses": "", "context": None, "parallel": None, "drafting": "fast"}})
            path.write_text(json.dumps(value), encoding="utf-8")
            self.assertEqual(data.load_settings(),
                             {"a": {"buses": "3", "context": 4096, "parallel": None, "drafting": "off"}})
            for i in range(70):
                data.remember_load({"profile": f"p{i}", "path": ""},
                                   {"buses": "", "context": None, "parallel": None, "drafting": "default"})
            saved = data.load_settings()
            self.assertLessEqual(len(saved), 64)
            self.assertIn("p69", saved)
            self.assertEqual(data.read()["models"]["selected"], {"profile": "p69", "path": ""})


if __name__ == "__main__":
    unittest.main()
