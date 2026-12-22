"""Windows-only offline fixtures. Optional --native CHECKER.exe ggufimport.dll."""
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "tools"))
import pack_windows as pack
import gguflib as gg
import drafter
import vision

NATIVE = None


def rows(start, count, size):
    return bytes((r * 53 + i * 29 + i // 7) % 256
                 for r in range(start, start + count) for i in range(size))


def synthetic(path):
    first, second = gg.shard_paths(str(path))
    kv = [gg.kv_record("general.architecture", 8, "qwen4exp"),
          gg.kv_record("qwen4exp.attention.compress_ratios", 9, [1, 4], 4)]
    for key, value in (("block_count", 48), ("ssm.state_size", 1), ("ssm.inner_size", 4),
                       ("ssm.group_count", 2), ("ssm.time_step_rank", 4)):
        kv.append(gg.kv_record("qwen4exp." + key, 4, value))
    tokens = ["a", "b", "ab", *vision.TOKENS.values()]
    kv.extend([gg.kv_record("tokenizer.ggml.model", 8, "gpt2"),
               gg.kv_record("tokenizer.ggml.pre", 8, "qwen35"),
               gg.kv_record("tokenizer.ggml.tokens", 9, tokens, 8),
               gg.kv_record("tokenizer.ggml.token_type", 9, [1]*3 + [3]*4, 4),
               gg.kv_record("tokenizer.ggml.merges", 9, ["a b"], 8),
               gg.kv_record("tokenizer.chat_template", 8, "line 1\nline 2")])
    gg.write(first, kv, [
        ("blk.0.ffn_gate_exps.weight", [128, 2, 2], 42, rows(10, 4, 36)),
        ("blk.1.attn_gate.weight", [64, 4], 8, rows(30, 4, 68)),
        ("float.weight", [1], 0, struct.pack("<f", 2.5))])
    gg.write(second, [], [
        ("blk.0.ffn_up_exps.weight", [128, 2, 2], 42, rows(20, 4, 36)),
        ("blk.1.ssm_out.weight", [512, 2], 14, rows(40, 2, 420))])


def projector(path):
    kv = [gg.kv_record("general.architecture", 8, "clip"),
          gg.kv_record("clip.projector_type", 8, "qwen3vl_merger")]
    for key in ("block_count", "image_size", "patch_size", "embedding_length", "attention.head_count",
                "feed_forward_length", "spatial_merge_size", "projection_dim"):
        kv.append(gg.kv_record("clip.vision." + key, 4, int(key != "block_count")))
    names = ["v.patch_embd.bias", "v.position_embd.weight"]
    names.extend(n + "." + k for n in ("v.post_ln", "mm.0", "mm.2") for k in ("weight", "bias"))
    gg.write(path, kv, [
        ("v.patch_embd.weight", [1]*4, 0, struct.pack("<f", 1)),
        ("v.patch_embd.weight.1", [1]*4, 0, struct.pack("<f", 2)),
        *((name, [1], 30, b"\x80\x3f") for name in names)])


DONOR = """      mtp.draft_head.weight u2 2x2 4 B  @0 int block=1x128,codes=u2
      blk.48.attn_qg.weight bf16 2x2 8 B  @0 checkpoint
      blk.48.ffn_gate_inp.weight bf16 2x2 8 B  @8 checkpoint
      blk.48.attn_q_norm.weight bf16 2 4 B  @16 checkpoint
"""
TRUNK = "      blk.1.ssm_out.weight q6_k 512x2 840 B  @24 ggufimport src=test\n"
PACKED = bytes(range(1, 61))


class PackTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(dir=pack.local(os.environ["TEMP"]))
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.model = self.root / "input #1"
        self.model.mkdir()
        self.first = self.model / ("test-" + pack.FIRST)
        synthetic(self.first)
        projector(self.model / pack.VISION)
        self.output = self.root / "final.rad"
        self.donor = self.root / "donor.rad"
        self.donor.write_bytes(b"\x80\x3f" * 10)
        for rel in ("rad-convert.exe", "rad-info.exe", "q4g_stub.dll", "kernels/libref.dll", "kernels/libr4d.dll",
                    "architectures/qwen4exp_gguf.dll", "quantizers/ggufimport.dll", "quantizers/libquant.dll"):
            p = self.root / rel
            p.parent.mkdir(exist_ok=True)
            p.touch()
        self.args = [str(self.model), str(self.output), "--bin", str(self.root), "--home", str(self.root),
                     "--host-kernel", str(self.root / "q4g_stub.dll")]
        self.calls = []
        self.gguf_donor = False
        self.packed = PACKED

    def fake_run(self, command, env, log):
        self.calls.append(log.name)
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "-1")
        self.assertEqual(env["BRILLIANCE_DEVICE"], "host")
        self.assertEqual(env["RADIANCE_KERNELS"], "q4g_stub,libref")
        self.assertFalse((Path(env["RADIANCE_HOME"]) / "kernels/libr4d.dll").exists())
        self.assertEqual(env["QPACK_SRC"], self.first.as_posix())
        work = log.parent
        if log.name == "donor.list":
            log.write_text(("  source quant  gguf\n" if self.gguf_donor else "  source quant  iqr-v4\n") + DONOR)
            return
        donor = (work / "donor.list").exists()
        if log.name == "pack.list":
            log.write_text("weight directory (5 entries)\n  ggufimport src=test\n" + TRUNK + (DONOR if donor else ""))
            return
        self.assertEqual(command[1], (work / "skel").as_posix())
        self.assertIn("--cpu", command)
        self.assertNotIn("--gpus", command)
        self.assertEqual("--reuse" in command, donor)
        target = command[command.index("-o") + 1]
        self.assertNotEqual(target, self.output)
        if log.name == "plan.log":
            self.assertIn("--plan-only", command)
            with (work / "skel/model.safetensors").open("rb") as f:
                header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                data = f.read()
            def tensor(n):
                a, b = header[n]["data_offsets"]
                return data[a:b]
            self.assertEqual(tensor("float.weight"), struct.pack("<f", 2.5))
            self.assertEqual(tensor("model.visual.patch_embed.proj.weight"), struct.pack("<ff", 1, 2))
            self.assertEqual((work / "skel/chat_template.jinja").read_bytes(), b"line 1\nline 2")
            self.assertIn("ggufimport src=$QPACK_SRC", (work / "skel/recipe.txt").read_text())
            with command[command.index("--sources") + 1].open("x") as f:
                def write(name, src, stored, enc="", shape=None):
                    print(json.dumps(dict(name=name, pieces=[{"tensor": src}], scales=[],
                                          stored=stored, encoding=enc, shape=shape)), file=f)
                for name, spec in header.items():
                    if spec["dtype"] == "I8":
                        self.assertEqual(tensor(name), bytes(len(tensor(name))))
                        write(name, name, "ggufimport src=" + env["QPACK_SRC"])
                if donor:
                    gain = b"\x80\x3f" if self.gguf_donor else b"\x00\x40"
                    self.assertEqual(tensor("mtp.layers.0.self_attn.q_norm.weight"), gain*2)
                    for n, (enc, shape, _, rule) in drafter.entries(work / "donor.list").items():
                        write(n, drafter.sources(n, shape)[0][0], rule, enc, shape)
            log.touch()
        else:
            self.assertNotIn("--plan-only", command)
            if donor:
                changed = (work / "changed.txt").read_text().splitlines()
                self.assertIn("blk.1.ssm_out.weight", changed)
                self.assertIn("mtp.layers.0.self_attn.q_norm.weight", changed)
                self.assertNotIn("lm_head.weight", changed)
            target.write_bytes(self.packed)
            log.write_text("--reuse: 1 weight(s), 4 B, copied" if donor else "")

    def invoke(self, *extra, run=None):
        with patch.object(pack, "run", run or self.fake_run):
            pack.pack(pack.parse_args(self.args + list(extra)))

    def test_donor(self):
        self.invoke("--donor", str(self.donor))
        self.assertEqual(self.calls, ["donor.list", "plan.log", "convert.log", "pack.list"])
        self.assertEqual(self.output.read_bytes(), PACKED)
        self.assertTrue(next(self.root.glob("qpack-*/pack.sha256")).is_file())
        self.assertIn("none of them empty", next(self.root.glob("qpack-*/check_pack.log")).read_text())

    def test_gguf_donor_gains_as_is(self):
        # A donor packed from a GGUF already holds the +1 (gguf-on-radiance v0.1.2's pack.sh check).
        self.gguf_donor = True
        self.invoke("--donor", str(self.donor))
        self.assertEqual(self.output.read_bytes(), PACKED)

    def test_empty_weight_refused(self):
        # gguf-on-radiance v0.1.3: a weight copied from a sparse donor's hole is all zeros.
        for zero in (slice(16, 20), slice(24, 60)):
            with self.subTest(zero=zero):
                packed = bytearray(PACKED)
                packed[zero] = bytes(zero.stop - zero.start)
                self.packed, self.calls = bytes(packed), []
                output = self.root / f"zero-{zero.start}.rad"
                args = self.args[:]
                args[1] = str(output)
                with patch.object(pack, "run", self.fake_run):
                    with self.assertRaisesRegex(ValueError, "empty weights"):
                        pack.pack(pack.parse_args(args + ["--donor", str(self.donor)]))
                self.assertFalse(output.exists())
                log = sorted(self.root.glob("qpack-*/check_pack.log"), key=os.path.getmtime)[-1]
                self.assertIn("all zeros", log.read_text())

    def test_plan_only(self):
        self.invoke("--no-mtp", "--plan-only")
        self.assertEqual(self.calls, ["plan.log"])
        self.assertFalse(self.output.exists())

    def test_no_mtp(self):
        self.invoke("--no-mtp")
        self.assertEqual(self.calls, ["plan.log", "convert.log", "pack.list"])

    def test_plan_refusal(self):
        def refusal(cmd, env, log):
            self.assertEqual(log.name, "plan.log")
            raise RuntimeError("plan refused")
        with self.assertRaisesRegex(RuntimeError, "plan refused"):
            self.invoke("--no-mtp", run=refusal)
        self.assertFalse(self.output.exists())

    def test_bad_plan(self):
        def wrong(*args):
            self.fake_run(*args)
            plan = args[-1].parent / "sources.jsonl"
            plan.write_text(plan.read_text().replace("ggufimport", "int"))
        with self.assertRaisesRegex(ValueError, "without ggufimport"):
            self.invoke("--no-mtp", run=wrong)
        self.assertEqual(self.calls, ["plan.log"])
        self.assertFalse(self.output.exists())

    def test_refused_reuse(self):
        def mismatch(cmd, env, log):
            self.fake_run(cmd, env, log)
            if log.name == "convert.log":
                log.write_text("--reuse: 0 weight(s)")
        with self.assertRaisesRegex(ValueError, "reuse count"):
            self.invoke("--donor", str(self.donor), run=mismatch)
        self.assertFalse(self.output.exists())

    def test_existing_and_late_output(self):
        def racing(cmd, env, log):
            self.fake_run(cmd, env, log)
            if log.name == "pack.list":
                self.output.write_bytes(b"winner")
        with self.assertRaises(FileExistsError):
            self.invoke("--no-mtp", run=racing)
        with self.assertRaises(FileExistsError):
            self.invoke("--no-mtp")
        self.assertEqual(self.output.read_bytes(), b"winner")

    def test_offline(self):
        for path in (r"\\example.invalid\share", "//host/share", "https://example.invalid/model",
                     r"\\?\D:\dir", r"D:relative", r"D:\input:stream", r"D:\..\bad"):
            with self.assertRaises(ValueError):
                pack.local(path)
        listing = self.root / "donor.list"
        listing.write_text(DONOR.replace("int block=1x128,codes=u2", r"ggufimport src=\\host\share"))
        with self.assertRaises(ValueError):
            pack.donor_entries(listing)

    def test_flash_next_calibration_provenance(self):
        listing = self.root / "donor.list"
        rule = "gptq block2=*x*,calib=calib/w4nl-calib,cd=3"
        fixture = DONOR.replace("int block=1x128,codes=u2", rule)
        listing.write_text(fixture)
        self.assertEqual(pack.donor_entries(listing)["mtp.draft_head.weight"][3], rule)
        for path in ("../outside", "calib/w4nl-calib/extra", "//host/share", "C:/local"):
            listing.write_text(fixture.replace("calib/w4nl-calib", path))
            with self.assertRaises(ValueError):
                pack.donor_entries(listing)

    def test_donor_as_is(self):
        listing = self.root / "donor.list"
        listing.write_text(DONOR)
        self.assertEqual(list(drafter.tensors(listing, self.donor, True))[-1][-1], b"\x80\x3f"*2)

    def test_hub_layout(self):
        subdir = self.model / "IQ1_M"
        subdir.mkdir()
        for shard in gg.shard_paths(str(self.first)):
            Path(shard).rename(subdir / Path(shard).name)
        self.assertEqual(pack.inputs(self.model), (subdir / self.first.name, self.model / pack.VISION))
        self.first.touch()
        with self.assertRaises(ValueError):
            pack.inputs(self.model)

    def test_format_selection(self):
        for fmt in pack.FORMATS[1:]:
            first = self.model / (fmt + "-00001-of-00002.gguf")
            synthetic(first)
            with self.assertRaises(ValueError):
                pack.inputs(self.model)
            for path in gg.shard_paths(str(self.first)):
                Path(path).unlink()
            self.assertEqual(pack.inputs(self.model)[0], first)
            self.first = first

    def test_new_blocks_and_ple_key(self):
        name = "blk.0.ple_key.weight"
        path = self.root / "types.gguf"
        formats = [(6, 32, 22), (11, 256, 110), (16, 256, 66), (17, 256, 74),
                   (18, 256, 98), (29, 256, 56), (42, 64, 18)]
        gg.write(path, [], [(name if t == 42 else f"blk.{t}.weight", [k, 1], t, bytes(size))
                            for t, k, size in formats])
        model = gg.GGUF(str(path))
        for t, k, size in formats:
            self.assertEqual(gg.TYPES[t][1:], (k, size))
        with self.assertRaises(SystemExit):
            pack.skeleton.ple_key(model, None)
        key = self.model / "ple_key-bf16.bin"
        for size in (127, 129):
            key.write_bytes(bytes(size))
            with self.assertRaises(SystemExit):
                pack.skeleton.ple_key(model, key)
        key.write_bytes(bytes(range(128)))
        self.assertEqual(pack.skeleton.ple_key(model, key), {name: bytes(range(128))})

    def test_shard_guards(self):
        extra = self.model / pack.FIRST
        extra.touch()
        with self.assertRaises(ValueError):
            pack.inputs(self.model)
        extra.unlink()
        second = Path(gg.shard_paths(str(self.first))[1])
        second.write_bytes(second.read_bytes()[:-160])
        with self.assertRaises(ValueError):
            gg.GGUF(str(self.first))
        second.unlink()
        with self.assertRaises(OSError):
            pack.inputs(self.model)

    def test_native(self):
        if not NATIVE:
            self.skipTest("pass --native CHECKER.exe ggufimport.dll to check the importer")
        checker, dll = map(pack.regular, NATIVE)
        first = self.root / "fixture-00001-of-00002.gguf"
        synthetic(first)
        env = pack.host_env(checker.parent, self.root, self.root, "libref", first)
        log = self.root / "blocks.log"
        try:
            pack.run([checker, dll], env, log)
        finally:
            if log.exists():
                print(log.read_text(errors="replace"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--native"]:
        if len(sys.argv) != 4:
            sys.exit("expected --native CHECKER.exe ggufimport.dll")
        NATIVE = sys.argv[2:]
        del sys.argv[1:]
    unittest.main()
