"""The Desktop's reader of the engine's versioned machine report (BRT W2).

A legacy report (no "schema") and any 1.x report give the same byte counts; a newer minor's additions are
ignored. An unsupported major or a malformed schema block is not used: the Desktop estimates, as with no
report, and the engine's live admission decides at launch. A malformed optional fact reads as unknown.
"""

import copy
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "win/dashboard"))
import catalog

GIB = 1 << 30
SOURCE = ("server:\n  process-per-card: false\nmodels:\n  sample:\n    model: sample.rad\n"
          "    tp: 2\n    placement: expert_tiered\n    host-pool-mib: 4096\n    expert-ram-mib: 1024\n")

# The legacy report exactly as radiance 02686f0df writes it (one discrete card, Windows budget block).
LEGACY = {
    "ram_total": 125 * GIB, "ram_avail": 100 * GIB, "floor": 6 * GIB,
    "cards": [{"name": "AMD Radeon AI PRO R9700", "bus": 3, "vram": 32 * GIB, "shared_budget": 60 * GIB,
               "shared_from_formula": False, "integrated": False}],
    "one_process_cap": [58 * GIB], "ppc_per_card": 58 * GIB, "ppc_room": 111 * GIB, "job_limit": -1,
    "recommendation": "one card: one process",
    "budget": {"floor": 7 * GIB, "ppc_floor": 10 * GIB, "fleet_reserve": 12 * GIB, "staging_reserve": GIB,
               "misc": 9 * GIB, "leader_misc": 11 * GIB, "follower_misc": 3 * GIB,
               "shared_budget": 60 * GIB, "shared_from_formula": False,
               "caps": [{"visible": 1, "proc_pin_cap": 12 * GIB, "pin_room": 11 * GIB, "limiting": "none"},
                        {"visible": 2, "proc_pin_cap": 5 * GIB, "pin_room": 4 * GIB, "limiting": "proc-pin-cap"}]},
}


def current(**changes):
    """A schema 1.1 report: the legacy fields plus the additions supervise.cpp writes."""
    report = copy.deepcopy(LEGACY)
    report.update({
        "schema": {"name": "brilliance.machine-report", "major": 1, "minor": 1},
        "captured_utc": "2026-12-14T01:39:05.123Z",
        "units": {"memory": "bytes", "time": "utc-iso8601-ms"},
        "producer": {"command": "radiance --machine-report --json", "device_runtime": False},
        "ram": {"total": 125 * GIB, "available": 100 * GIB, "source": "os-memory-status"},
        "card_facts": [{"index": 0, "id": "pci-bus:3",
                        "pci": {"vendor": 4098, "device": 30033, "domain": None, "bus": 3, "slot": None,
                                "function": None, "source": "d3dkmt-adapter-address"},
                        "vram": {"bytes": 32 * GIB, "source": "dxgi-dedicated-video-memory"},
                        "shared_budget": {"bytes": 60 * GIB, "source": "dxgi-non-local-budget"},
                        "integrated": {"value": False, "rule": "dedicated-below-2GiB"}}],
        "limits": {"shared_budget": 60 * GIB, "ppc_per_card": 58 * GIB, "ppc_room": 111 * GIB,
                   "job_limit": None, "job_limit_source": "unset", "discrete_cards": 1},
        "unknown": [],
        "not_measured": ["card_vram_in_use", "card_vram_other_processes", "card_live_local_budget",
                         "profile_identity", "requested_layout", "effective_layout", "tier_counts_and_bytes"],
    })
    report.update(changes)
    return report


NO_CARD_FACTS = {"slot": None, "function": None, "process_local": None, "other_processes": None}
NO_SAMPLES = {"machine": None, "budget": None, "other_processes": None}
# The reading times machine_snapshot passes on for facts12(): RAM and other programs' GPU memory, each its own span.
SPANS = {"machine": {"from": "2026-12-14T01:39:05.000Z", "to": "2026-12-14T01:39:05.007Z"},
         "other_processes": {"from": "2026-12-14T01:39:05.010Z", "to": "2026-12-14T01:39:05.090Z"}}


def facts12(**changes):
    """A schema 1.2 report: 1.1 plus the sample times, PCI device and function, and process_local."""
    report = current(schema={"name": "brilliance.machine-report", "major": 1, "minor": 2})
    report["samples"] = {
        "machine": {"from": "2026-12-14T01:39:05.000Z", "to": "2026-12-14T01:39:05.007Z",
                    "source": "system-clock", "covers": ["ram", "card_facts", "limits"]},
        "budget": {"from": "2026-12-14T01:39:05.120Z", "to": "2026-12-14T01:39:05.122Z",
                   "source": "system-clock", "covers": ["budget"]},
        "other_processes": {"from": "2026-12-14T01:39:05.010Z", "to": "2026-12-14T01:39:05.090Z",
                            "source": "system-clock", "covers": ["card_facts.other_processes"]}}
    row = report["card_facts"][0]
    row["pci"].update(slot=0, function=0)
    row["process_local"] = {"scope": "reporting-process", "budget": 30 * GIB, "usage": 0,
                            "source": "dxgi-local-segment"}
    row["other_processes"] = {"bytes": 0, "source": "windows-gpu-process-memory-dedicated"}
    report["not_measured"].remove("card_vram_other_processes")
    report.update(changes)
    return report


def read(report):
    """machine_budget over a fake engine whose --machine-report --json prints `report`."""
    with patch("catalog.subprocess.run") as run:
        run.return_value.stdout = (report if isinstance(report, bytes) else json.dumps(report).encode())
        return catalog.machine_budget(Path(sys.executable))


def snapshot(report):
    """machine_snapshot over a fake engine whose --machine-report --json prints `report`."""
    with patch("catalog.subprocess.run") as run:
        run.return_value.stdout = (report if isinstance(report, bytes) else json.dumps(report).encode())
        return catalog.machine_snapshot(Path(sys.executable))


class MachineReportTests(unittest.TestCase):
    def test_legacy_report_is_read_as_before(self):
        budget = read(LEGACY)
        self.assertEqual(budget["rooms"], {1: 11 * GIB, 2: 4 * GIB})
        self.assertEqual(budget["floor"], 7 * GIB)
        self.assertEqual(budget["report"], {"major": 1, "minor": 0, "legacy": True, "captured_utc": None,
                                            "samples": NO_SAMPLES, "cards": []})

    def test_current_report_gives_the_same_bytes_and_its_facts(self):
        legacy, now = read(LEGACY), read(current())
        for key in ("floor", "ppc_floor", "misc", "leader_misc", "follower_misc", "staging_reserve", "rooms"):
            self.assertEqual(now[key], legacy[key], key)
        self.assertEqual(now["report"], {"major": 1, "minor": 1, "legacy": False,
                                         "captured_utc": "2026-12-14T01:39:05.123Z",
                                         "samples": NO_SAMPLES,
                                         "cards": [{"id": "pci-bus:3", "bus": 3, **NO_CARD_FACTS}]})

    def test_newer_minor_additions_are_ignored(self):
        report = current(schema={"name": "brilliance.machine-report", "major": 1, "minor": 7},
                         ledger={"future": [1, 2, 3]})
        report["budget"]["future_field"] = {"anything": True}
        report["card_facts"][0]["pci"]["slot"] = 0
        budget = read(report)
        self.assertEqual(budget["rooms"], {1: 11 * GIB, 2: 4 * GIB})
        self.assertEqual(budget["report"]["minor"], 7)

    def test_unsupported_major_and_malformed_schema_fall_through(self):
        bad = [
            {"name": "brilliance.machine-report", "major": 2, "minor": 0},
            {"name": "brilliance.machine-report", "major": 0, "minor": 9},
            {"name": "brilliance.machine-report", "major": "1", "minor": 1},
            {"name": "brilliance.machine-report", "major": True, "minor": 1},
            {"name": "brilliance.machine-report", "major": 1, "minor": -1},
            {"name": "brilliance.machine-report", "major": 1},
            {"name": "other.report", "major": 1, "minor": 1},
            {"major": 1, "minor": 1},
            "1.1", None, [],
        ]
        for schema in bad:
            with self.subTest(schema=schema):
                self.assertIsNone(read(current(schema=schema)))
        self.assertIsNone(read([LEGACY]))
        self.assertIsNone(read(b"machine report: DXGI could not list the adapters\n"))

    def test_missing_or_bad_byte_counts_fall_through(self):
        for drop in ("floor", "caps", "follower_misc"):
            with self.subTest(drop=drop):
                report = current()
                del report["budget"][drop]
                self.assertIsNone(read(report))
        report = current()
        del report["budget"]
        self.assertIsNone(read(report))
        report = current()
        report["budget"]["caps"][0]["pin_room"] = 13 * GIB
        self.assertIsNone(read(report))

    def test_malformed_optional_facts_read_as_unknown(self):
        report = current(captured_utc="yesterday", card_facts=[
            {"index": 0, "id": "pci-bus:4", "pci": {"bus": 3}},
            {"index": 1, "id": None, "pci": {"bus": None}},
            {"index": 2, "id": "pci-bus:300", "pci": {"bus": 300}},
            "card", {"index": 3, "id": "pci-bus:9", "pci": {"bus": 9}}])
        facts = read(report)["report"]
        self.assertIsNone(facts["captured_utc"])
        self.assertEqual(facts["cards"], [{"id": "pci-bus:9", "bus": 9, **NO_CARD_FACTS}])
        facts = read(current(captured_utc=None, card_facts="none"))["report"]
        self.assertIsNone(facts["captured_utc"])
        self.assertEqual(facts["cards"], [])

    def test_v12_facts_keep_sample_times_and_scopes(self):
        legacy, now = read(LEGACY), read(facts12())
        for key in ("floor", "ppc_floor", "misc", "leader_misc", "follower_misc", "staging_reserve", "rooms"):
            self.assertEqual(now[key], legacy[key], key)
        facts = now["report"]
        self.assertEqual(facts["minor"], 2)
        self.assertEqual(facts["captured_utc"], "2026-12-14T01:39:05.123Z")
        self.assertEqual(facts["samples"], {
            "machine": {"from": "2026-12-14T01:39:05.000Z", "to": "2026-12-14T01:39:05.007Z"},
            "budget": {"from": "2026-12-14T01:39:05.120Z", "to": "2026-12-14T01:39:05.122Z"},
            "other_processes": {"from": "2026-12-14T01:39:05.010Z", "to": "2026-12-14T01:39:05.090Z"}})
        # A real 0 from the counters stays 0.
        self.assertEqual(facts["cards"], [{"id": "pci-bus:3", "bus": 3, "slot": 0, "function": 0,
                                           "process_local": {"budget": 30 * GIB, "usage": 0},
                                           "other_processes": 0}])
        # The reporting process's local budget is not the card's VRAM or the non-local budget.
        self.assertNotEqual(facts["cards"][0]["process_local"]["budget"], now["shared_budget"])

    def test_v12_missing_and_partial_readings_stay_unknown(self):
        report = facts12()
        report["samples"]["machine"]["to"] = None
        report["samples"]["budget"] = {"from": None, "to": None, "source": "system-clock"}
        row = report["card_facts"][0]
        row["pci"].update(slot=32, function=None)
        row["process_local"].update(budget=None, usage=0)
        row["other_processes"].update(bytes=None, source="unavailable")
        del report["samples"]["other_processes"]
        facts = read(report)["report"]
        self.assertEqual(facts["samples"], NO_SAMPLES)
        self.assertEqual(facts["cards"], [{"id": "pci-bus:3", "bus": 3, "slot": None, "function": None,
                                           "process_local": {"budget": None, "usage": 0},
                                           "other_processes": None}])
        for others in ({"bytes": -1}, {"bytes": True}, {"bytes": "0"}, 0, None):
            with self.subTest(others=others):
                report = facts12()
                report["card_facts"][0]["other_processes"] = others
                self.assertIsNone(read(report)["report"]["cards"][0]["other_processes"])
        for local in ({"scope": "card", "budget": 30 * GIB, "usage": 0}, {"budget": 30 * GIB}, "30",
                      {"scope": "reporting-process", "budget": -1, "usage": True}):
            with self.subTest(local=local):
                report = facts12()
                report["card_facts"][0]["process_local"] = local
                cards = read(report)["report"]["cards"]
                self.assertEqual(cards[0]["process_local"],
                                 None if not isinstance(local, dict) or "scope" not in local
                                 or local["scope"] != "reporting-process" else {"budget": None, "usage": None})
        report = facts12(samples="later")
        del report["card_facts"][0]["process_local"]
        facts = read(report)["report"]
        self.assertEqual(facts["samples"], NO_SAMPLES)
        self.assertIsNone(facts["cards"][0]["process_local"])

    def test_duplicate_bus_identifies_neither_card(self):
        twin = copy.deepcopy(facts12()["card_facts"][0])
        twin.update(index=1)
        twin["pci"]["function"] = 1
        report = facts12(card_facts=[facts12()["card_facts"][0], twin])
        budget = read(report)
        self.assertEqual(budget["report"]["cards"], [])
        self.assertEqual(budget["rooms"], {1: 11 * GIB, 2: 4 * GIB})
        # The 1.2 producer writes a null id for both; a distinct third card is still identified.
        third = copy.deepcopy(twin)
        third.update(index=2, id="pci-bus:9")
        third["pci"]["bus"] = 9
        nulls = [dict(row, id=None) for row in report["card_facts"]]
        cards = read(facts12(card_facts=nulls + [third]))["report"]["cards"]
        self.assertEqual([card["id"] for card in cards], ["pci-bus:9"])

    def test_unknown_cap_is_not_zero(self):
        report = current()
        report["budget"]["caps"][1].update(proc_pin_cap=None, pin_room=None, limiting="unknown-budget")
        self.assertIsNone(read(report)["rooms"][2])

    def test_unusable_report_estimates_like_no_report(self):
        with tempfile.TemporaryDirectory() as scratch:
            win = Path(scratch)
            (win / "profiles").mkdir()
            (win / "profiles/sample.yaml").write_text(SOURCE, encoding="utf-8")
            for report, estimated in ((LEGACY, False), (current(), False), (facts12(), False),
                                      (current(schema={"name": "brilliance.machine-report", "major": 2,
                                                       "minor": 0}), True)):
                with self.subTest(estimated=estimated):
                    store = catalog.Catalog(win, win, exe=Path(sys.executable))
                    with patch("catalog.subprocess.run") as run:
                        run.return_value.stdout = json.dumps(report).encode()
                        item = store.profiles({})["sample"].info([], win)
                    self.assertIs(item["host_estimated"], estimated)
                    self.assertEqual(item["pin_room"], None if estimated else 4 * GIB)

    def test_reader_matches_the_engine_schema(self):
        header = (ROOT / "core/ppc/supervise.h").read_text(encoding="utf-8")
        name = re.search(r'kReportSchema\s*=\s*"([^"]+)"', header)
        major = re.search(r"kReportMajor\s*=\s*(\d+)\s*;", header)
        self.assertTrue(name and major, "core/ppc/supervise.h: kReportSchema or kReportMajor moved")
        self.assertEqual(catalog.REPORT_SCHEMA, name[1])
        self.assertEqual(catalog.REPORT_MAJOR, int(major[1]))
        source = (ROOT / "core/ppc/supervise.cpp").read_text(encoding="utf-8")
        for field in ("schema", "captured_utc", "card_facts", "id", "pci", "bus", "samples", "from", "to",
                      "slot", "function", "process_local", "scope", "budget", "usage",
                      "other_processes", "bytes"):
            self.assertIn(f'\\"{field}\\"', source, f"supervise.cpp no longer writes {field}")


class MachineSnapshotTests(unittest.TestCase):
    """The estimate panel's fresh host-only machine reading: synthetic reports only."""

    def test_each_reading_runs_the_trusted_engine_afresh_and_host_only(self):
        exe = Path(sys.executable)
        with tempfile.TemporaryDirectory() as scratch:
            win = Path(scratch)
            store = catalog.Catalog(win, win, exe=exe)
            with patch("catalog.subprocess.run") as run:
                run.return_value.stdout = json.dumps(facts12()).encode()
                budget = store.budget
                first, second = catalog.machine_snapshot(store.exe), catalog.machine_snapshot(store.exe)
                # The session's cached budget is neither re-read nor replaced.
                self.assertIs(store.budget, budget)
        self.assertEqual(run.call_count, 3)
        for made in run.call_args_list:
            self.assertEqual(made.args, ([str(exe.resolve()), "--machine-report", "--json"],))
            self.assertEqual(made.kwargs["timeout"], 10)
            self.assertFalse(made.kwargs.keys() & {"env", "cwd", "shell", "input"})
        self.assertEqual(first, second)

    def test_a_reading_gives_its_time_available_ram_and_each_identified_card(self):
        report = facts12()
        report["ram"]["available"] = 20 * GIB
        report["card_facts"][0]["other_processes"]["bytes"] = 9 * GIB
        self.assertEqual(snapshot(report), {"captured_utc": "2026-12-14T01:39:05.123Z", "available": 20 * GIB,
                                            "cards": {"pci-bus:3": {"other_processes": 9 * GIB}},
                                            "samples": SPANS})
        # A real 0 stays 0; a 1.1 report has no reading of other programs, which is unknown, not 0.
        self.assertEqual(snapshot(facts12())["cards"], {"pci-bus:3": {"other_processes": 0}})
        self.assertEqual(snapshot(current()), {"captured_utc": "2026-12-14T01:39:05.123Z", "available": 100 * GIB,
                                               "cards": {"pci-bus:3": {"other_processes": None}},
                                               "samples": {"machine": None, "other_processes": None}})

    def test_unknown_readings_stay_unknown_at_the_boundaries(self):
        for value, shown in ((0, 0), (2**53 - 1, 2**53 - 1), (2**53, None), (-1, None), (True, None),
                             ("1", None), (1.5, None), (None, None)):
            with self.subTest(value=value):
                report = facts12()
                report["ram"]["available"] = value
                report["card_facts"][0]["other_processes"]["bytes"] = value
                got = snapshot(report)
                self.assertEqual((got["available"], got["cards"]["pci-bus:3"]["other_processes"]), (shown, shown))
        for ram in (None, "lots", [], {"total": GIB}):
            with self.subTest(ram=ram):
                self.assertIsNone(snapshot(facts12(ram=ram))["available"])

    def test_a_bus_two_rows_report_names_no_card(self):
        twin = copy.deepcopy(facts12()["card_facts"][0])
        twin.update(index=1)
        twin["pci"]["function"] = 1
        self.assertEqual(snapshot(facts12(card_facts=[facts12()["card_facts"][0], twin]))["cards"], {})
        self.assertEqual(snapshot(facts12(card_facts="none"))["cards"], {})

    def test_an_unusable_report_or_run_is_unavailable(self):
        for report in (LEGACY, current(schema={"name": "brilliance.machine-report", "major": 2, "minor": 0}),
                       current(schema="1.1"), facts12(captured_utc=None), facts12(captured_utc="yesterday"),
                       facts12(captured_utc="2026-02-30T01:39:05.123Z"),
                       facts12(captured_utc="2026-12-14T24:00:00.000Z"),
                       facts12(captured_utc="2026-12-14T01:39:05.123+00:00"), [facts12()], "report", None,
                       b"machine report: DXGI could not list the adapters\n", b"\xff\xfe", b"[" * 100_000):
            with self.subTest(report=str(report)[:40]):
                self.assertIsNone(snapshot(report))
        for failure in (subprocess.TimeoutExpired("report", 10), subprocess.CalledProcessError(1, "report"),
                        OSError("denied"), PermissionError("denied")):
            with self.subTest(failure=failure), patch("catalog.subprocess.run", side_effect=failure):
                self.assertIsNone(catalog.machine_snapshot(Path(sys.executable)))
        with patch("catalog.subprocess.run") as run:
            for exe in (None, Path(sys.executable).parent / "missing.exe", Path(sys.executable).parent):
                with self.subTest(exe=exe):
                    self.assertIsNone(catalog.machine_snapshot(exe))
            run.assert_not_called()

    def test_a_reading_names_no_path_process_or_adapter(self):
        report = facts12(producer={"command": "C:\\Brilliance\\bin\\radiance.exe --machine-report",
                                   "device_runtime": False},
                         unknown=[{"field": "C:\\Users\\me", "reason": "os-memory-query-failed"}])
        report["card_facts"][0]["name"] = "AMD Radeon AI PRO R9700"
        got = snapshot(report)
        self.assertEqual(got.keys(), {"captured_utc", "available", "cards", "samples"})
        shown = json.dumps(got)
        for text in ("\\\\", "/", "radiance", "Radeon", "Users", "source", "process_local"):
            self.assertNotIn(text, shown)

    def test_each_reading_keeps_its_own_time_not_the_capture_time(self):
        # BRT review F4: the capture time comes after both readings, so it is passed on as before, but each
        # reading's own span is what freshness compares. The budget sample is not passed on.
        got = snapshot(facts12())
        self.assertEqual(got["captured_utc"], "2026-12-14T01:39:05.123Z")
        self.assertEqual(got["samples"], SPANS)
        self.assertNotIn("budget", got["samples"])

    def test_a_reading_time_at_its_boundaries(self):
        # One instant (from == to) is a valid span, also when the fractions have different lengths; from one
        # nanosecond after to is malformed, as is a whole second after.
        for start, end, shown in (
                ("2026-12-14T01:39:05.010Z", "2026-12-14T01:39:05.010Z", True),
                ("2026-12-14T01:39:05.1Z", "2026-12-14T01:39:05.100000000Z", True),
                ("2026-12-14T01:39:05Z", "2026-12-14T01:39:05.000000001Z", True),
                ("2026-12-14T01:39:05.000000001Z", "2026-12-14T01:39:05Z", False),
                ("2026-12-14T01:39:05.010000001Z", "2026-12-14T01:39:05.010Z", False),
                ("2026-12-14T01:39:06Z", "2026-12-14T01:39:05.999Z", False),
                ("2026-12-14T23:59:59.999Z", "2026-12-15T00:00:00Z", True)):
            with self.subTest(start=start, end=end):
                report = facts12()
                report["samples"]["other_processes"].update({"from": start, "to": end})
                got = snapshot(report)["samples"]
                self.assertEqual(got["other_processes"], {"from": start, "to": end} if shown else "malformed")
                self.assertEqual(got["machine"], SPANS["machine"])

    def test_missing_unknown_and_malformed_reading_times_stay_apart(self):
        # Missing: the report gives no time for the reading. Unknown: it wrote an end as unread (null).
        # Malformed: it wrote something that is not a real UTC instant, or the ends out of order.
        cases = [("missing", lambda report: report.pop("samples"), None),
                 ("not a block", lambda report: report.update(samples="later"), None),
                 ("absent", lambda report: report["samples"].pop("other_processes"), None),
                 ("not a span", lambda report: report["samples"].update(other_processes=["a", "b"]), None),
                 ("null span", lambda report: report["samples"].update(other_processes=None), None),
                 ("both unread", lambda report: report["samples"]["other_processes"].update({"from": None, "to": None}),
                  "unknown"),
                 ("end unread", lambda report: report["samples"]["other_processes"].update({"to": None}), "unknown"),
                 ("start unread", lambda report: report["samples"]["other_processes"].pop("from"), "unknown"),
                 ("no date", lambda report: report["samples"]["other_processes"].update({"to": "yesterday"}),
                  "malformed"),
                 ("not a day", lambda report: report["samples"]["other_processes"].update(
                     {"from": "2026-02-30T01:39:05.010Z"}), "malformed"),
                 ("offset", lambda report: report["samples"]["other_processes"].update(
                     {"to": "2026-12-14T01:39:05.090+00:00"}), "malformed"),
                 ("number", lambda report: report["samples"]["other_processes"].update({"from": 1765676345010}),
                  "malformed"),
                 ("bad and unread", lambda report: report["samples"]["other_processes"].update(
                     {"from": True, "to": None}), "malformed"),
                 ("reversed", lambda report: report["samples"]["other_processes"].update(
                     {"from": "2026-12-14T01:39:05.090Z", "to": "2026-12-14T01:39:05.010Z"}), "malformed")]
        for label, change, shown in cases:
            with self.subTest(label):
                report = facts12()
                change(report)
                got = snapshot(report)
                # The figures and the capture time are kept: only the reading's time is not known.
                self.assertEqual(got["captured_utc"], "2026-12-14T01:39:05.123Z")
                self.assertEqual((got["available"], got["cards"]), (100 * GIB, {"pci-bus:3": {"other_processes": 0}}))
                self.assertEqual(got["samples"]["other_processes"], shown)
                whole = label in ("missing", "not a block")
                self.assertEqual(got["samples"]["machine"], None if whole else SPANS["machine"])
                self.assertNotIn("yesterday", json.dumps(got))

    def test_a_partial_reading_times_each_figure_on_its_own(self):
        # RAM timed, other programs not, and the reverse: each span stands alone.
        report = facts12()
        report["samples"]["other_processes"]["to"] = None
        self.assertEqual(snapshot(report)["samples"], {"machine": SPANS["machine"], "other_processes": "unknown"})
        report = facts12()
        report["samples"]["machine"]["from"] = "05.000"
        self.assertEqual(snapshot(report)["samples"], {"machine": "malformed",
                                                       "other_processes": SPANS["other_processes"]})
        # A 1.2 report whose capture time is unusable is still unavailable, whatever its spans.
        self.assertIsNone(snapshot(facts12(captured_utc="2026-12-14T24:00:00.000Z")))

    def test_stamps_must_name_a_real_utc_instant(self):
        for stamp in ("2026-12-14T01:39:05Z", "2026-12-14T01:39:05.1Z", "2026-12-14T01:39:05.123456789Z",
                      "2024-02-29T23:59:59.999Z"):
            with self.subTest(stamp=stamp):
                self.assertEqual(catalog.utc_stamp(stamp), stamp)
        for stamp in ("2026-02-29T00:00:00Z", "2026-12-14T01:60:05Z", "2026-12-14T01:39:05.1234567890Z",
                      "2026-12-14T01:39:05", "2026-12-14t01:39:05Z", " 2026-12-14T01:39:05Z", "0000-01-01T00:00:00Z",
                      1765676345123, None, b"2026-12-14T01:39:05Z"):
            with self.subTest(stamp=stamp):
                self.assertIsNone(catalog.utc_stamp(stamp))


class SessionReadingTests(unittest.TestCase):
    """The session's machine reading (Catalog.read_budget): the catalog never waits on it, one reader runs at a
    time, and a failed reading is tried again on a bounded schedule, a later success replacing the estimates."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        win = Path(scratch.name)
        (win / "profiles").mkdir()
        (win / "profiles/sample.yaml").write_text(SOURCE, encoding="utf-8")
        self.store = catalog.Catalog(win, win / "user", exe=Path(sys.executable))
        self.budget = read(current())
        self.assertIsNotNone(self.budget)
        self.gate, self.started = threading.Event(), threading.Event()
        self.addCleanup(self.gate.set)
        self.running = self.most = 0
        self.count = threading.Lock()

    def held(self, _exe):
        """machine_budget held until the test releases it, counting readers that run at once."""
        with self.count:
            self.running += 1
            self.most = max(self.most, self.running)
        self.started.set()
        self.gate.wait(10)
        with self.count:
            self.running -= 1
        return self.budget

    def figures(self, view):
        item, = view["profiles"]
        return item["host_estimated"], item["pin_room"]

    def test_the_catalog_returns_while_the_reading_is_held(self):
        with patch("catalog.machine_budget", side_effect=self.held) as reader:
            began = time.monotonic()
            view = self.store.list()
            self.assertLess(time.monotonic() - began, 5)
            self.assertTrue(self.started.wait(5))
            # Host estimates until the reading finishes, and the catalog says the reading is under way.
            self.assertEqual(view["memory_reading"], "reading")
            self.assertEqual(self.figures(view), (True, None))
            self.assertEqual(self.store.list()["memory_reading"], "reading")
            self.assertEqual(self.store.budget_state(), "reading")
            self.gate.set()
            self.assertEqual(self.store.read_budget(wait=5), (self.budget, "read"))
            view = self.store.list()
        self.assertEqual(reader.call_count, 1)
        self.assertEqual(view["memory_reading"], "read")
        self.assertEqual(self.figures(view), (False, 4 * GIB))

    def test_one_reader_at_a_time(self):
        with patch("catalog.machine_budget", side_effect=self.held) as reader:
            results = []
            askers = [threading.Thread(target=lambda: results.append(self.store.read_budget(retry=True)))
                      for _ in range(4)]
            askers += [threading.Thread(target=lambda: results.append(self.store.list()["memory_reading"]))
                       for _ in range(2)]
            # A launch waits for the reading in flight rather than starting its own.
            askers += [threading.Thread(target=lambda: results.append(self.store.budget)) for _ in range(2)]
            for asker in askers:
                asker.start()
            self.assertTrue(self.started.wait(5))
            time.sleep(0.2)
            self.gate.set()
            for asker in askers:
                asker.join(10)
        self.assertEqual(reader.call_count, 1)
        self.assertEqual(self.most, 1)
        self.assertEqual(len(results), 8)
        self.assertEqual(results.count(self.budget), 2)
        self.assertEqual(self.store.read_budget(), (self.budget, "read"))

    def test_a_failed_reading_is_tried_again_and_a_later_success_replaces_the_estimates(self):
        now = [1000.0]
        clock = SimpleNamespace(monotonic=lambda: now[0])
        with patch("catalog.machine_budget", side_effect=[None, self.budget]) as reader, \
                patch("catalog.time", clock), patch("catalog.BUDGET_RETRY_S", (60,)):
            self.assertEqual(self.store.read_budget(wait=5), (None, "unavailable"))
            view = self.store.list()
            self.assertEqual(view["memory_reading"], "unavailable")
            self.assertEqual(self.figures(view), (True, None))
            # Before its wait has passed nothing starts another engine run: not the catalog, a launch or a retry.
            self.assertFalse(self.store.budget_retry_due())
            self.assertIsNone(self.store.budget)
            self.assertEqual(self.store.read_budget(retry=True), (None, "unavailable"))
            self.assertEqual(reader.call_count, 1)
            now[0] += 60
            self.assertTrue(self.store.budget_retry_due())
            # Only a retry starts it: the catalog and a launch still use what is known.
            self.store.list()
            self.assertIsNone(self.store.budget)
            self.assertEqual(reader.call_count, 1)
            self.assertEqual(self.store.read_budget(retry=True, wait=5), (self.budget, "read"))
            view = self.store.list()
        self.assertEqual(reader.call_count, 2)
        self.assertEqual(view["memory_reading"], "read")
        self.assertEqual(self.figures(view), (False, 4 * GIB))
        self.assertFalse(self.store.budget_retry_due())

    def test_retries_stop_after_the_last_wait(self):
        now = [1000.0]
        clock = SimpleNamespace(monotonic=lambda: now[0])
        with patch("catalog.machine_budget", return_value=None) as reader, \
                patch("catalog.time", clock), patch("catalog.BUDGET_RETRY_S", (10, 20)):
            self.store.read_budget(wait=5)
            for wait in (10, 20):
                now[0] += wait
                self.assertTrue(self.store.budget_retry_due())
                self.assertEqual(self.store.read_budget(retry=True, wait=5), (None, "unavailable"))
            now[0] += 10_000
            self.assertFalse(self.store.budget_retry_due())
            self.store.read_budget(retry=True, wait=5)
        self.assertEqual(reader.call_count, 3)

    def test_no_engine_is_unavailable_without_a_reader(self):
        self.store.exe = self.store.win / "missing.exe"
        with patch("catalog.machine_budget") as reader:
            self.assertEqual(self.store.list()["memory_reading"], "unavailable")
            self.assertIsNone(self.store.budget)
            self.assertFalse(self.store.budget_retry_due())
        reader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
