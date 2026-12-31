"""Offline regression coverage for the registry and proof importer."""
from collections import Counter
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "dashboard"))
import verified_models as registry

spec = importlib.util.spec_from_file_location("proof_importer", WIN / "tools/verified_models.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class VerifiedModelsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "libexec/brilliance/verified-models.json"
        self.raw = tool.read(tool.REGISTRY)

    def test_server_proof_batch(self):
        # Anchor this evidence batch only. New batches may add files and routes.
        public = registry.catalog(WIN)["models"]
        self.assertEqual(len(public), len(self.raw["models"]))
        self.assertEqual(len(public), len({m["id"] for m in public}))
        cases = {}
        for m in public:
            self.assertTrue(m["url"].startswith("https://huggingface.co/" + m["repo"]))
            for run in m["runs"]:
                if run["build"].startswith("2a700d5c3") and run["edition"] == "server" and run["date"] == "2026-12-28":
                    cases[run["case"]] = m, run
        models = {m["id"]: m for m, _ in cases.values()}
        self.assertEqual((len(models), len(cases)), (49, 57))
        self.assertEqual(Counter(m["provider"] for m in models.values()), {"radiance": 40, "ktq": 9})
        self.assertEqual(Counter(m["format"] for m in models.values()), {"rad": 45, "checkpoint": 4})
        self.assertTrue(all(m["sha256"] and m["bytes"] for m in models.values() if m["source"] == "rad"))
        self.assertTrue(all(r["result"] == "pass" and r["hardware"] == "R9700" for _, r in cases.values()))
        self.assertEqual(cases["134"][1]["cards"], 4)
        self.assertEqual(cases["134"][1]["buses"], [3, 6, 9, 32])
        self.assertEqual(cases["134"][0]["download_profile"], "nemochonk-nano-ktq-next-m382-4card")
        self.assertIn("/v1-next/", cases["134"][0]["url"])
        self.assertIn("required tool", cases["117"][1]["checks"])
        self.assertNotIn("automatic tool", cases["117"][1]["checks"])
        self.assertIn("automatic tool", cases["hykt"][1]["checks"])
        self.assertIn("two video orders", cases["hykt"][1]["checks"])
        self.assertEqual(cases["hykt"][1]["cards"], 2)
        self.assertEqual(cases["guard"][1]["checks"], ["classification"])
        self.assertEqual(cases["local"][0]["id"], cases["q25"][0]["id"])
        for case in ("116", "118", "121", "139"):
            self.assertEqual(cases[case][1]["mode"], "custom")
            self.assertIn("file fallback", " ".join(cases[case][1]["limitations"]))
        for case in ("40", "50", "52", "67", "95", "97", "105", "115", "116", "118", "121", "127", "139"):
            self.assertIsNone(cases[case][0]["download_profile"], case)
        older, newer = cases["60"][0], cases["62"][0]
        self.assertEqual(older["file"], newer["file"])
        for key in ("id", "revision", "bytes", "sha256", "url", "download_profile"):
            self.assertNotEqual(older[key], newer[key])

    def test_glimmer_qad_iq4r_package_proofs(self):
        profile = "muse-glimmer-1.5-30b-qad-iq4r-1card"
        [model] = [m for m in registry.validate(self.raw)["models"] if m["download_profile"] == profile]
        self.assertEqual(model["repo"], "magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-IQR-V4")
        self.assertEqual(model["revision"], "c35045ed934d625d2cd12712ba92fff1dea16952")
        self.assertEqual(model["bytes"], 20371193856)
        self.assertEqual(model["sha256"], "0a5bdb87b6f94a9201601771944881784944a1f34eb1fbec763eb66fad3a4e45")
        runs = [r for r in model["runs"] if r["case"] == "glimmer-qad-iq4r" and r["build"].startswith("61296f581")]
        self.assertCountEqual([r["edition"] for r in runs], ["full", "server"])
        for r in runs:
            self.assertEqual((r["profile"], r["provider"], r["reader"]), (profile, "radiance", "museglimmer"))
            self.assertEqual((r["mode"], r["buses"], r["result"]), ("profile", [3], "pass"))
            self.assertCountEqual(r["checks"], ["chat", "picture"])

    def test_every_download_still_matches(self):
        for m in registry.validate(self.raw)["models"]:
            if m["download_profile"]:
                self.assertTrue(registry.matches_profile(WIN, m), m["name"])

    def test_server_refresh_and_corrected_package(self):
        public = registry.catalog(WIN)["models"]

        def batch(build):
            return {r["case"]: (m, r) for m in public for r in m["runs"]
                    if r["build"] == build and r["edition"] == "server" and r["date"] == "2026-12-29"}

        cases = batch("7e45ed2b023cce86fcd77df056ce765782cc75ad")
        repeats = batch("f0613164f0268642c8c980c5d8fad6152730993a")
        models = {m["id"]: m for m, _ in cases.values()}
        self.assertEqual((len(models), len(cases)), (60, 68))
        self.assertEqual(Counter(m["provider"] for m in models.values()), {"radiance": 47, "ktq": 13})
        self.assertEqual(Counter(r["provider"] for _, r in cases.values()), {"radiance": 54, "ktq": 14})
        self.assertEqual(Counter(m["format"] for m in models.values()), {"rad": 56, "checkpoint": 4})
        self.assertEqual(set(repeats), {"nvme6", "nvme9", "nvme10"})
        for case, (model, repeat) in repeats.items():
            original, run = cases[case]
            self.assertEqual(model["id"], original["id"])
            self.assertEqual(repeat, dict(run, build=repeat["build"]))
        for _, run in cases.values():
            self.assertEqual(run["version"], {"radiance": "2.14.0", "ktq": "2.14.0-r0.7.15"}[run["provider"]])
            self.assertEqual(run["hardware"], "R9700")
        self.assertEqual({key for key, (_, r) in cases.items() if "required tool" in r["checks"]},
                         {"58", "117", "137"})
        for i in range(11):
            model, run = cases[f"nvme{i}"]
            self.assertTrue(model["bytes"] and model["sha256"])
            self.assertEqual(run["mode"], "profile" if i < 5 else "override" if i < 8 else "custom")
            self.assertEqual(model["download_profile"], run["profile"] if 1 <= i <= 4 else None)
        self.assertEqual(cases["nvme0"][0]["revision"], "f23af8e6")
        self.assertEqual(cases["nvme4"][1]["checks"], ["chat", "automatic tool"])
        self.assertIn("disk fallback", " ".join(cases["nvme4"][1]["limitations"]))
        self.assertTrue(cases["nvme5"][0]["repo"].startswith("dad-vibes/"))
        self.assertEqual(cases["nvme5"][0]["sha256"],
                         "639d44c67f7b5b3793732d42ffef8c1eaede502dc69f5cfb77fbe3483a8ce7e5")
        self.assertEqual(cases["nvme6"][0]["revision"], "55a158458c48806f745b01dc5112ec418991bf88")
        self.assertEqual(cases["nvme7"][0]["revision"], "b2cc2604d3030ede81749d50f21e8d001f5c7340")
        self.assertEqual(cases["nvme8"][1]["checks"], ["embed"])
        self.assertEqual(cases["nvme9"][1]["reader"], "nemotron35_embed_ktq")
        self.assertEqual(cases["nvme10"][1]["reader"], "gemma4_ktq")

    def test_package_is_data_only_and_profile_drift_disables_download(self):
        marker = self.root / "unexpected"
        for name in ("dashboard/verified_models.py", "engine/model_plugins.py", "catalog.py"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"open({str(marker)!r}, 'w').close()", encoding="utf-8")
        self.assertEqual(registry.catalog(self.root)["models"], [])
        model = next(m for m in self.raw["models"] if m["download_profile"])
        save(self.path, {"schema": 1, "models": [model]})
        profile = "profiles/" + model["download_profile"] + ".yaml"
        path = self.root / profile
        path.parent.mkdir()
        self.assertIsNone(registry.catalog(self.root)["models"][0]["download_profile"])
        path.write_bytes((WIN / profile).read_bytes())
        self.assertEqual(registry.catalog(self.root)["models"][0]["download_profile"], model["download_profile"])
        path.write_bytes(path.read_bytes().replace(model["revision"].encode(), b"f" * 40))
        self.assertIsNone(registry.catalog(self.root)["models"][0]["download_profile"])
        self.assertFalse(marker.exists())

    def test_reject_malformed_and_private_data(self):
        model = next(m for m in self.raw["models"] if m["download_profile"])
        for change in ({"repo": "owner/.."}, {"file": "../other.rad"}, {"file": "C:/local.rad"},
                       {"url": "https://invalid.example"}, {"bytes": True}, {"runs": []},
                       {"name": "file:///private"}, {"download_profile": "../unsafe"},
                       {"sha256": "123"}, {"revision": "main"}, {"limitations": ["private\\path"]}):
            save(self.path, {"schema": 1, "models": [dict(model, **change)]})
            self.assertEqual(registry.catalog(self.root)["models"], [], change)
        for change in ({"provider": "unknown"}, {"result": "fail"}, {"buses": [3, 3]},
                       {"profile": "C:/temp"}, {"checks": ["unproven"]}, {"date": "2026-02-30"}):
            item = dict(model, runs=[dict(model["runs"][0], **change)])
            save(self.path, {"schema": 1, "models": [item]})
            self.assertEqual(registry.catalog(self.root)["models"], [], change)
        save(self.path, {"schema": 1, "models": [model, model]})
        self.assertEqual(registry.catalog(self.root)["models"], [])
        self.path.write_bytes(b"{")
        self.assertEqual(registry.catalog(self.root)["models"], [])

    def sample_batch(self, profile_root="D:/models/hf", receipt_root="C:/models/hf"):
        folder, pkg = self.root, self.root / "pkg"
        key = "profiles/sample.yaml"
        rev = "1" * 40
        body = f"# brilliance-fetch: owner/model {rev} small.rad\n    model: {profile_root}/owner/model/small.rad\n    tp: 1\n"
        (pkg / "profiles").mkdir(parents=True, exist_ok=True)
        (pkg / key).write_bytes(body.encode())
        save(pkg / "MANIFEST.json", dict(source_commit="a" * 40, source_dirty=False, edition="server",
                                        files={key: hashlib.sha256(body.encode()).hexdigest()},
                                        components={"provider_versions": {"radiance": "2.13.0"}}))
        save(pkg / "libexec/brilliance/model-catalog.json", dict(schema=1, version="1.0", variants={}, downloads=[]))
        common = dict(id="sample", file=f"{receipt_root}/owner/model/small.rad", profile="sample", provider="radiance")
        case = dict(common, job="batch", evidence="runs/batch/sample", reader="reader", kind="chat", extensions=[],
                    buses="3", passed=True, original_result=True, exit0=True, tests=["proof", "chat1", "chat2"],
                    errors=[], notes="")
        route = dict(common, model=[common["file"].replace(receipt_root, profile_root)], claims=["reader"], buses=["3"],
                     observed=["share/radiance/architectures/reader.dll"], errors=[])
        save(folder / "proofs.json", dict(latest=[case], missing=[]))
        save(folder / "verified.json", dict(routes=[route], other=[]))
        save(folder / "coverage.json", [dict(role="RAD", file=common["file"], status="Pass", case="sample")])
        save(folder / "inventory.json", [dict(file=common["file"], size=1000)])
        evidence = folder / case["evidence"]
        arm = dict(job="batch", stopped=True, exit0=True, client=0, guard={"tripped": False}, problems=[],
                   spec=dict(common, dll="reader", kind="chat", tools=False, picture=False, model="sample",
                             required=[], cards=1, buses="3", ppc=False, override=""))
        arm["pass"] = True
        save(evidence / "arm.json", arm)
        save(evidence / "proof.json", dict(model="sample", kind="chat", failed=[]))
        for name in ("chat1", "chat2"):
            save(evidence / (name + ".json"), {})
        return case, arm, route

    def test_import_reconciles_receipts_and_preserves_history(self):
        case, arm, _ = self.sample_batch()
        folder = self.root
        evidence = folder / case["evidence"]

        def read_batch(day="2026-12-28"):
            return tool.import_proofs(folder, day, "R9700")

        batch = read_batch()
        self.assertEqual(batch["models"][0]["download_profile"], "sample")
        self.assertEqual(tool.merge(batch, copy.deepcopy(batch)), batch)
        merged = tool.merge(batch, read_batch("2026-12-29"))
        self.assertEqual(len(merged["models"][0]["runs"]), 2)
        for change in ({"exit0": False}, {"pass": False}, {"guard": {"tripped": True}},
                       {"spec": dict(arm["spec"], dll="other")}, {"spec": dict(arm["spec"], cards=2)}):
            save(evidence / "arm.json", dict(arm, **change))
            with self.assertRaises(ValueError):
                read_batch()
        save(evidence / "arm.json", arm)
        save(evidence / "tool-required.json", {})
        with self.assertRaises(ValueError):
            read_batch()
        (evidence / "tool-required.json").unlink()
        save(evidence / "proof.json", dict(model="sample", kind="chat", failed=["chat1"]))
        with self.assertRaises(ValueError):
            read_batch()

    def test_portable_hub_paths(self):
        for profile_root, receipt_root in (("brl://hf", "brl://hf"),
                                           ("brl://hf", "C:/models/hf"),
                                           ("D:/models/hf", "brl://hf")):
            with self.subTest(profile=profile_root, receipt=receipt_root):
                _, _, route = self.sample_batch(profile_root, receipt_root)
                batch = tool.import_proofs(self.root, "2026-12-28", "R9700")
                self.assertEqual(batch["models"][0]["repo"], "owner/model")
                self.assertEqual(batch["models"][0]["file"], "small.rad")
                self.assertEqual(batch["models"][0]["download_profile"], "sample")
                self.assertEqual(route["model"], [f"{profile_root}/owner/model/small.rad"])
        self.assertEqual(tool.hub_path("brl://hf/owner/model/small.rad"), "owner/model/small.rad")
        for bad in ("brl://hf/", "brl://hf/../model.rad", "brl://other/owner/model/small.rad",
                    "brl:/hf/owner/model/small.rad", "brl://hf/owner/model/.."):
            with self.subTest(path=bad):
                with self.assertRaisesRegex(ValueError, "Review unexpected model location"):
                    tool.hub_path(bad)

    def test_staged_override_and_partial_recheck(self):
        case, arm, route = self.sample_batch()
        folder, repeat = self.root, self.root / "rechecked"
        path = "C:/models/hf/owner/other/other.rad"
        extra = dict(case, id="nvme6", file=path, evidence="runs/batch/nvme6")
        spec = dict(arm["spec"], id="nvme6", file=path, override=path)
        observed = dict(route, id="nvme6", file=path, model=[path])
        staged = dict(id="nvme6", file=path, size=500, source="Hub", revision="2" * 40,
                      staging_sha256="3" * 64, notes="private/path")
        staging = folder / "local/new.json"
        save(staging, dict(models=[staged]))
        manifest = tool.read(folder / "pkg/MANIFEST.json")
        save(repeat / "pkg/MANIFEST.json", dict(manifest, source_commit="b" * 40))
        for name in ("profiles/sample.yaml", "libexec/brilliance/model-catalog.json"):
            target = repeat / "pkg" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((folder / "pkg" / name).read_bytes())
        for root in (folder, repeat):
            full = root == folder
            save(root / "plan.json", {"sample": arm["spec"], "nvme6": spec})
            save(root / "inventory.json", [dict(file=case["file"], size=1000), dict(file=path, size=500)])
            save(root / "coverage.json", [
                dict(role="RAD", file=case["file"], case="sample", status="Pass" if full else "Pending"),
                dict(role="RAD", file=path, case="nvme6", status="Pass")])
            save(root / "verified.json", dict(routes=[route, observed] if full else [observed], other=[]))
            rows = [case, extra] if full else [extra]
            save(root / "proofs.json", dict(latest=rows, missing=[] if full else ["sample"],
                                           attempts={r["id"]: [r] for r in rows}))
            evidence = root / extra["evidence"]
            save(evidence / "arm.json", dict(arm, spec=spec))
            for name in ("chat1", "chat2", "proof"):
                save(evidence / (name + ".json"), tool.read(folder / case["evidence"] / (name + ".json")))

        def read_both():
            return tool.import_proofs(folder, "2026-12-29", "R9700", rechecked=True)

        with patch.multiple(tool, STAGED_NAMES={"nvme6": "Other"}, RECHECKED={"nvme6"},
                            STAGING_SHA256=hashlib.sha256(staging.read_bytes()).hexdigest()):
            data = read_both()
            self.assertNotIn("private/path", json.dumps(data))
            models = {m["file"]: m for m in data["models"]}
            self.assertEqual(len(models["small.rad"]["runs"]), 1)
            other = models["other.rad"]
            self.assertEqual([r["build"] for r in other["runs"]], ["a" * 40, "b" * 40])
            self.assertEqual(other["revision"], staged["revision"])
            self.assertEqual(other["sha256"], staged["staging_sha256"])
            self.assertIsNone(other["download_profile"])
            with self.assertRaises(ValueError):
                tool.import_proofs(repeat, "2026-12-29", "R9700")
            proof = tool.read(repeat / "proofs.json")
            save(repeat / "proofs.json", dict(proof, missing=[]))
            with self.assertRaisesRegex(ValueError, "Incomplete planned launches"):
                read_both()
            save(repeat / "proofs.json", proof)
            save(repeat / "inventory.json", [dict(file=path, size=501)])
            with self.assertRaisesRegex(ValueError, "Staging identity mismatch"):
                read_both()
            save(staging, dict(models=[dict(staged, revision="4" * 40)]))
            with self.assertRaisesRegex(ValueError, "changed staging summary"):
                read_both()


if __name__ == "__main__":
    unittest.main()
