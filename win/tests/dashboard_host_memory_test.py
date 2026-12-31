"""Keep the Desktop's switch estimate in sync with host and process-per-card admission."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "win/dashboard"))
import catalog
from profile_fit import GIB, profile_fit

HOST = "core/place/host_admit.h"
PPC = "core/ppc/job.h"
CARDS = [{"bytes": 32 * GIB}] * 4
ROWS = (40 << 20) + 8192  # 32 MiB down, 8 MiB up, one header and one reply
SOURCE = ("server:\n  process-per-card: false\nmodels:\n  sample:\n    model: sample.rad\n"
          "    tp: 2\n    placement: expert_tiered\n    host-pool-mib: 4096\n    expert-ram-mib: 1024\n")


def block():
    return {"floor": 7 * GIB, "ppc_floor": 10 * GIB, "misc": 9 * GIB, "leader_misc": 11 * GIB,
            "follower_misc": 3 * GIB, "staging_reserve": GIB, "fleet_reserve": 12 * GIB,
            "caps": [{"visible": 2, "proc_pin_cap": 5 * GIB, "pin_room": 4 * GIB},
                     {"visible": 1, "proc_pin_cap": 12 * GIB, "pin_room": 11 * GIB},
                     {"visible": 4, "proc_pin_cap": 0, "pin_room": 0}]}


def engine_bytes(header, name):
    source = (ROOT / header).read_text(encoding="utf-8")
    definitions = re.findall(rf"^\s*constexpr\s+int64_t\s+{name}\s*=\s*([^;]+);", source, re.M)
    if len(definitions) != 1:
        raise AssertionError(f"{header}: expected one definition of {name}, found {len(definitions)}")
    expression = definitions[0].strip()
    if expression == "hb::kDefaultHostFloor":
        return engine_bytes("core/device/host_policy.h", "kDefaultHostFloor")
    shift = re.fullmatch(r"\(int64_t\)\s*(\d+)\s*<<\s*(\d+)", expression)
    if shift:
        return int(shift[1]) << int(shift[2])
    multiple = re.fullmatch(r"(\d+)\s*\*\s*(kGiB|kMiB)", expression)
    if multiple and name != multiple[2]:
        return int(multiple[1]) * engine_bytes(header, multiple[2])
    raise AssertionError(f"{header}: cannot parse {name} = {expression}; update the drift test")


class HostMemoryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"BRILLIANCE_MAILBOX_SECTIONS": "",
                                                "BRILLIANCE_PPC_PIN_LIMIT_GIB": ""}))
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.win = Path(scratch.name)
        (self.win / "profiles").mkdir()
        self.path = self.win / "profiles/sample.yaml"
        self.path.write_text(SOURCE, encoding="utf-8")

    def profile(self, budget):
        engine = Path(sys.executable)
        store = catalog.Catalog(self.win, self.win, exe=engine)
        with patch("catalog.subprocess.run") as run:
            run.return_value.stdout = json.dumps({"budget": budget}).encode()
            profile = store.profiles({})["sample"]
            store.profiles({})
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], [str(engine.resolve()), "--machine-report", "--json"])
        return profile

    def test_report_bytes_and_explicit_headroom(self):
        profile = self.profile(block())
        self.assertEqual(profile.switch_host_bytes(SOURCE), 21 * GIB)
        self.assertEqual(profile.switch_host_bytes(SOURCE + "    host-headroom-mib: 12288\n"), 26 * GIB)
        self.assertEqual(profile.switch_host_bytes(SOURCE.replace("false", "true")), 29 * GIB + ROWS)
        item = profile.info([], self.win)
        self.assertEqual(item["host_bytes"], 21 * GIB)
        self.assertEqual(profile_fit(item, CARDS, 20 * GIB)["state"], "short")
        self.assertEqual(profile_fit(item, CARDS, 21 * GIB)["state"], "fits")

    def test_pool_uses_post_staging_room_at_process_visibility(self):
        profile = self.profile(block())
        def fit(source):
            return profile_fit(profile.info([], self.win, source), CARDS, 128 * GIB)
        self.assertEqual(fit(SOURCE)["state"], "fits")
        self.assertEqual(fit(SOURCE.replace("4096", "4097"))["state"], "fits")  # whole MiB per rank
        self.assertIn("pin cap", fit(SOURCE.replace("4096", "4098"))["reason"])
        four = SOURCE.replace("tp: 2", "tp: 4")
        self.assertEqual(fit(four)["state"], "short")
        self.assertEqual(fit(four.replace("4096", "0"))["state"], "fits")
        ppc = four.replace("false", "true")
        self.assertEqual(fit(ppc.replace("4096", "45056"))["state"], "fits")
        self.assertIn("per rank", fit(ppc.replace("4096", "45060"))["reason"])

    def test_ppc_handoff_is_per_process_and_prefix_can_replicate(self):
        profile = self.profile(block())
        text = SOURCE.replace("false", "true") + "    prefix-cache-mib: 4096\n    handoff-pool-mib: 2048\n"
        item = profile.info([], self.win, text)
        # 2 GiB of expert pool and 2 GiB of handoff per process. The busiest
        # rank uses another 2 to 4 GiB depending on sharding and replication.
        self.assertEqual(item["host_bytes"], 37 * GIB + ROWS)
        self.assertEqual(profile.switch_host_bytes(text), item["host_bytes"])
        for room, state in ((6 * GIB - 1, "short"), (6 * GIB, "unknown"),
                            (8 * GIB - 1, "unknown"), (8 * GIB, "fits")):
            with self.subTest(room=room):
                fit = profile_fit(dict(item, pin_room=room), CARDS, 64 * GIB)
                self.assertEqual(fit["state"], state)
                if state == "unknown":
                    self.assertIn("prefix cache", fit["reason"])
        self.assertEqual(profile_fit(item, CARDS, 37 * GIB)["state"], "short")
        self.assertEqual(profile_fit(item, CARDS, 37 * GIB + ROWS)["state"], "unknown")
        self.assertEqual(profile_fit(item, CARDS, 41 * GIB + ROWS)["state"], "fits")
        one = profile.info([], self.win, text.replace("true", "false"))
        self.assertEqual(one["host_bytes"], 27 * GIB)
        self.assertEqual(profile_fit(dict(one, pin_room=10 * GIB), CARDS, 27 * GIB)["state"], "fits")
        disabled = profile.info([], self.win, text + "    no-prefix-cache: true\n")
        self.assertEqual(disabled["host_bytes"], 29 * GIB + ROWS)
        self.assertEqual(disabled["handoff_pool_mib"], 0)

    def test_without_the_line_the_pools_decide_the_processes(self):
        profile = self.profile(block())
        auto = SOURCE.replace("  process-per-card: false\n", "  port: 8000\n")
        self.assertEqual(profile.info([], self.win, auto)["pin_ranks"], 1)          # 4 GiB, all the room there is
        self.assertEqual(profile.switch_host_bytes(auto), 21 * GIB)
        for more, extra in ((auto.replace("4096", "4098"), 2), (auto + "    prefix-cache-mib: 1\n", 1),
                            (auto + "    handoff-pool-mib: 1\n", 0)):
            item = profile.info([], self.win, more)
            self.assertEqual(item["pin_ranks"], 2)
            self.assertEqual(item["pin_room"], 11 * GIB)
            self.assertEqual(item["host_bytes"], 29 * GIB + ROWS + (extra << 20))
        disabled = auto + "    prefix-cache-mib: 1\n    no-prefix-cache: true\n"
        self.assertEqual(profile.info([], self.win, disabled)["pin_ranks"], 1)
        self.assertEqual(profile.switch_host_bytes(disabled), 21 * GIB)
        one = auto.replace("tp: 2", "tp: 1").replace("4096", "20480")
        self.assertEqual(profile.info([], self.win, one)["pin_ranks"], 1)
        self.assertEqual(self.profile(None).info([], self.win, auto.replace("4096", "65536"))["pin_ranks"], 1)

    def test_auto_needs_supported_ranks_and_more_pin_capacity(self):
        budget = block()
        budget["caps"].append({"visible": 9, "proc_pin_cap": 0, "pin_room": 0})
        profile = self.profile(budget)
        auto = SOURCE.replace("false", "auto").replace("4096", "4098")
        def ranks(text):
            return profile.info([], self.win, text)["pin_ranks"]
        self.assertEqual(ranks(auto), 2)
        self.assertEqual(ranks(auto.replace("tp: 2", "tp: 9")), 1)
        self.assertEqual(ranks(auto + "    p2p: on\n"), 1)
        self.assertEqual(ranks(auto.replace("auto", "auto\n  ppc-pin-limit-gib: 5")), 1)
        with patch.dict(os.environ, {"BRILLIANCE_PPC_PIN_LIMIT_GIB": "4.5"}):
            self.assertEqual(ranks(auto), 1)
            self.assertEqual(ranks(auto.replace("auto", "true")), 2)
        with patch.dict(os.environ, {"BRILLIANCE_MAILBOX_SECTIONS": "off"}):
            self.assertEqual(ranks(auto), 1)
        budget["caps"][1].update(proc_pin_cap=2 * GIB, pin_room=GIB)
        self.assertEqual(self.profile(budget).info([], self.win, auto)["pin_ranks"], 1)
        single = SOURCE.replace("false", "true").replace("tp: 2", "tp: 1")
        self.assertEqual(profile.switch_host_bytes(single), 21 * GIB)

    def test_unknown_cap_stays_unknown_in_local_fit(self):
        budget = block()
        budget["caps"][0].update(proc_pin_cap=None, pin_room=None)
        item = self.profile(budget).info([], self.win)
        hint = profile_fit(item, CARDS)
        self.assertEqual(hint["state"], "unknown")
        self.assertIn("Pin cap unknown", hint["reason"])
        self.assertFalse(item["host_estimated"])
        item["entries"][0]["placement"] = None
        self.assertIn("Pin cap unknown", profile_fit(item, CARDS)["reason"])
        item["download_gib"] = 120
        self.assertEqual(profile_fit(item, CARDS)["state"], "short")

    def test_missing_old_or_bad_report_uses_estimates(self):
        for budget in (None, {}, {**block(), "floor": False}, {**block(), "caps": [{"visible": 1}]}):
            with self.subTest(budget=budget):
                profile = self.profile(budget)
                self.assertEqual(profile.switch_host_bytes(SOURCE.replace("false", "true")), 21 * GIB + ROWS)
                item = profile.info([], self.win)
                self.assertTrue(item["host_estimated"])
                self.assertIn("estimated", profile_fit(item, CARDS)["reason"])
        with patch("catalog.subprocess.run", side_effect=subprocess.TimeoutExpired("report", 10)):
            self.assertIsNone(catalog.machine_budget(Path(sys.executable)))
        self.assertIsNone(catalog.machine_budget(self.win / "missing.exe"))

    def test_switch_host_allowances(self):
        header = (ROOT / PPC).read_text(encoding="utf-8")
        self.assertRegex(header, rf"\bkMaxRanks\s*=\s*{catalog.PPC_MAX_RANKS};")
        self.assertRegex(header, rf"\bkRowsReplyBytes\s*=\s*{catalog.PPC_ROWS_REPLY};")
        self.assertRegex(header, rf"\b{catalog.PPC_ROWS_HEADER}\s*\+\s*kRowsDownBytes")
        for desktop, header, name in (
            ("HOST_RAM_FLOOR_MIB", HOST, "kHostRamFloor"),
            ("HOST_RAM_FLOOR_MIB", PPC, "kDefaultFloor"),
            ("HOST_MISC_MIB", "core/device/host_policy.h", "kHostMiscAllowance"),
            ("HOST_MISC_MIB", PPC, "kLeaderMisc"),
            ("PPC_FOLLOWER_MISC_MIB", PPC, "kFollowerMisc"),
            ("PPC_ROWS_MIB", PPC, "kRowsDownBytes"),
            ("PPC_FOLLOWER_ROWS_MIB", PPC, "kRowsUpBytes"),
        ):
            with self.subTest(engine=name):
                mib = getattr(catalog, desktop)
                expected = engine_bytes(header, name)
                self.assertEqual(mib << 20, expected,
                                 f"win/dashboard/catalog.py {desktop} = {mib} MiB; "
                                 f"{header} {name} = {expected / (1 << 20):g} MiB")


if __name__ == "__main__":
    unittest.main()
