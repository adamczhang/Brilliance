"""Native Memory extension: tools, legacy TXT formats, path safety and limits."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

import goose_memory
from goose_memory import Memory

EMPTY_INSTRUCTIONS = goose_memory.BASE_INSTRUCTIONS + "\n\n" + goose_memory.MEMORY_FOLLOW_UP


class MemoryTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.global_dir = self.root / "global-memory"
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.local_dir = self.workspace / ".goose" / "memory"
        self.memory = Memory(self.global_dir, self.workspace)

    def call(self, name, arguments, meta=None):
        return self.memory.call(name, arguments, {} if meta is None else meta)

    def text(self, result):
        self.assertEqual(set(result), {"content"})
        self.assertEqual(len(result["content"]), 1)
        self.assertEqual(result["content"][0]["type"], "text")
        return result["content"][0]["text"]

    def retrieved(self, result):
        text = self.text(result)
        self.assertTrue(text.startswith("Retrieved memories: "))
        return json.loads(text[len("Retrieved memories: "):])

    def test_tools_match_probe_descriptors(self):
        tools = self.memory.tools()
        self.assertEqual([tool["name"] for tool in tools],
                         ["remember_memory", "remove_memory_category",
                          "remove_specific_memory", "retrieve_memories"])
        for tool in tools:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertEqual(tool["inputSchema"]["$schema"],
                             "https://json-schema.org/draft/2020-12/schema")
            self.assertIn("is_global", tool["inputSchema"]["required"])
            self.assertEqual(tool["inputSchema"]["properties"]["is_global"]["type"], "boolean")
        tools[0]["name"] = "changed"
        self.assertEqual(self.memory.tools()[0]["name"], "remember_memory")
        self.assertIn("*", tools[-1]["inputSchema"]["properties"]["category"]["description"])

    def test_empty_instructions(self):
        self.assertIn("Ask before saving", self.memory.instructions())
        self.assertIn("%APPDATA%", self.memory.instructions())
        self.assertFalse(self.global_dir.exists())

    def test_instructions_include_only_global_memories(self):
        self.global_dir.mkdir()
        global_file = self.global_dir / "prefs.txt"
        raw = b"# tags here\nUse metric units\n\nPlain preference\n\n"
        global_file.write_bytes(raw)
        self.local_dir.mkdir(parents=True)
        (self.local_dir / "secret.txt").write_bytes(b"Local only\n\n")
        text = self.memory.instructions()
        self.assertTrue(text.startswith(EMPTY_INSTRUCTIONS))
        self.assertTrue(text.endswith(
            "\n\nGlobal Memories:\n\nCategory: prefs\n- Use metric units\n- Plain preference\n"))
        self.assertNotIn("Local only", text)
        self.assertEqual(global_file.read_bytes(), raw)

    def test_instructions_limit_global_memories(self):
        self.global_dir.mkdir()
        for index in range(80):
            entries = "\n\n".join(
                f"item {index}-{line} " + "x" * 400 for line in range(20)) + "\n\n"
            (self.global_dir / f"cat{index:02d}.txt").write_bytes(entries.encode("utf-8"))
        text = self.memory.instructions()
        self.assertIn("Global Memories:", text)
        self.assertIn("Additional global memories", text)
        self.assertLessEqual(len(text), len(EMPTY_INSTRUCTIONS) + goose_memory.INSTRUCTION_MEMORY_LIMIT)

    def test_instructions_skip_bad_and_oversized_global_files(self):
        self.global_dir.mkdir()
        (self.global_dir / "bad.txt").write_bytes(b"\xff\xfe")
        (self.global_dir / "huge.txt").write_bytes(b"x" * (goose_memory.MAX_FILE_BYTES + 1))
        (self.global_dir / "good.txt").write_bytes(b"visible global\n\n")
        text = self.memory.instructions()
        self.assertIn("- visible global\n", text)
        self.assertNotIn("Category: bad", text)
        self.assertNotIn("Category: huge", text)

    def test_remember_local_and_global_formats_and_lazy_dirs(self):
        self.assertFalse(self.local_dir.exists())
        self.assertFalse(self.global_dir.exists())
        result = self.call("remember_memory", {
            "category": "work", "data": "Use metric units",
            "tags": ["units", "prefs"], "is_global": False})
        self.assertEqual(self.text(result), "Stored memory in category: work")
        self.assertEqual((self.local_dir / "work.txt").read_bytes(),
                         b"# units prefs\nUse metric units\n\n")
        self.assertFalse(self.global_dir.exists())
        self.call("remember_memory", {
            "category": "work", "data": "Second line", "is_global": False})
        self.assertEqual((self.local_dir / "work.txt").read_bytes(),
                         b"# units prefs\nUse metric units\n\nSecond line\n\n")
        self.call("remember_memory", {
            "category": "global note", "data": "Remember globally", "is_global": True})
        self.assertEqual((self.global_dir / "global note.txt").read_bytes(),
                         b"Remember globally\n\n")
        names = sorted(path.name for path in self.local_dir.iterdir())
        self.assertIn("work.txt", names)
        self.assertIn(".lock", names)
        self.assertFalse(any(name.endswith(".tmp") for name in names))

    def test_remember_creates_missing_workspace(self):
        workspace = self.root / "new-workspace"
        memory = Memory(self.global_dir, workspace)
        memory.call("remember_memory", {
            "category": "notes", "data": "created", "is_global": False}, {})
        self.assertEqual((workspace / ".goose/memory/notes.txt").read_bytes(), b"created\n\n")

    def test_remember_normalizes_legacy_separator_on_append(self):
        self.local_dir.mkdir(parents=True)
        path = self.local_dir / "legacy.txt"
        path.write_bytes(b"old memory")
        self.call("remember_memory", {
            "category": "legacy", "data": "new memory", "is_global": False})
        self.assertEqual(path.read_bytes(), b"old memory\n\nnew memory\n\n")

    def test_retrieve_legacy_tags_categories_and_wildcard(self):
        self.local_dir.mkdir(parents=True)
        legacy = b"# alpha beta\nline one\nline two\n\nplain entry\n\n# alpha beta\nsecond tagged\n\n"
        notes = self.local_dir / "notes.txt"
        notes.write_bytes(legacy)
        (self.local_dir / "other.txt").write_bytes(b"other data\n\n")
        (self.local_dir / "ignore.md").write_bytes(b"not memory\n")
        (self.local_dir / "folder.txt").mkdir()
        if os.name != "nt":
            (self.local_dir / "work:api.txt").write_bytes(b"legacy invalid\n\n")
        specific = self.retrieved(self.call("retrieve_memories", {
            "category": "notes", "is_global": False}))
        self.assertEqual(specific, {
            "alpha beta": ["line one", "line two", "second tagged"],
            "untagged": ["plain entry"],
        })
        everything = self.retrieved(self.call("retrieve_memories", {
            "category": "*", "is_global": False}))
        self.assertEqual(everything, {
            "notes": ["line one", "line two", "plain entry", "second tagged"],
            "other": ["other data"],
        })
        self.assertEqual(notes.read_bytes(), legacy)
        missing = self.call("retrieve_memories", {"category": "missing", "is_global": False})
        self.assertEqual(self.text(missing), "Retrieved memories: {}")

    def test_retrieve_legacy_bom_and_crlf_read_in_place(self):
        self.local_dir.mkdir(parents=True)
        path = self.local_dir / "notes.txt"
        raw = b"\xef\xbb\xbf# tag\r\nline one\r\nline two\r\n\r\nplain\r\n\r\n"
        path.write_bytes(raw)
        payload = self.retrieved(self.call("retrieve_memories", {
            "category": "notes", "is_global": False}))
        self.assertEqual(payload, {"tag": ["line one", "line two"], "untagged": ["plain"]})
        self.assertEqual(path.read_bytes(), raw)

    def test_retrieve_global_memories(self):
        self.call("remember_memory", {
            "category": "prefs", "data": "global value", "tags": ["tag"], "is_global": True})
        payload = self.retrieved(self.call("retrieve_memories", {
            "category": "prefs", "is_global": True}))
        self.assertEqual(payload, {"tag": ["global value"]})

    def test_remove_specific_memory_keeps_others(self):
        self.call("remember_memory", {
            "category": "work", "data": "keep this", "is_global": False})
        self.call("remember_memory", {
            "category": "work", "data": "remove this", "tags": ["old"], "is_global": False})
        result = self.call("remove_specific_memory", {
            "category": "work", "memory_content": "remove this", "is_global": False})
        self.assertEqual(self.text(result), "Removed specific memory from category: work")
        content = (self.local_dir / "work.txt").read_text(encoding="utf-8")
        self.assertIn("keep this", content)
        self.assertNotIn("remove this", content)
        self.assertNotIn("# old", content)
        missing = self.call("remove_specific_memory", {
            "category": "missing", "memory_content": "anything", "is_global": False})
        self.assertEqual(self.text(missing), "No matching memory in category: missing")

    def test_cloud_workspace_allows_non_redirecting_placeholders_only_in_project(self):
        original = Path.lstat
        target = self.workspace
        tag = 0x9000301A

        def cloud_attrs(item):
            attrs = original(item)
            if item != target:
                return attrs
            return SimpleNamespace(st_mode=attrs.st_mode, st_nlink=attrs.st_nlink,
                                   st_file_attributes=0x400, st_reparse_tag=tag)

        with patch.object(Path, "lstat", cloud_attrs):
            self.call("remember_memory", {"category": "cloud", "data": "ok", "is_global": False})
            self.assertEqual(self.retrieved(self.call("retrieve_memories", {
                "category": "cloud", "is_global": False})), {"untagged": ["ok"]})
            tag = 0xA0000003  # Mount point
            with self.assertRaises(ValueError):
                self.call("retrieve_memories", {"category": "cloud", "is_global": False})
            for target in (self.local_dir.parent, self.local_dir, self.local_dir / "cloud.txt"):
                tag = 0x9000F01A
                self.assertEqual(self.retrieved(self.call("retrieve_memories", {
                    "category": "cloud", "is_global": False})), {"untagged": ["ok"]})
                tag = 0xA000000C
                with self.assertRaises(ValueError):
                    self.call("retrieve_memories", {"category": "cloud", "is_global": False})
            self.global_dir.mkdir(exist_ok=True)
            target, tag = self.global_dir, 0x9000001A
            with self.assertRaises(ValueError):
                self.call("retrieve_memories", {"category": "cloud", "is_global": True})

    def test_remove_specific_memory_matches_exact_content_not_substrings_or_tags(self):
        self.call("remember_memory", {
            "category": "work", "data": "alpha", "is_global": False})
        self.call("remember_memory", {
            "category": "work", "data": "alpha beta", "is_global": False})
        self.call("remember_memory", {
            "category": "work", "data": "tagged body", "tags": ["old"], "is_global": False})
        self.call("remove_specific_memory", {
            "category": "work", "memory_content": "alpha", "is_global": False})
        self.call("remove_specific_memory", {
            "category": "work", "memory_content": "old", "is_global": False})
        payload = self.retrieved(self.call("retrieve_memories", {
            "category": "work", "is_global": False}))
        self.assertEqual(payload, {
            "untagged": ["alpha beta"],
            "old": ["tagged body"],
        })

    def test_remove_specific_memory_duplicate_removes_only_one(self):
        self.local_dir.mkdir(parents=True)
        path = self.local_dir / "dups.txt"
        path.write_bytes(b"same\n\nsame\n\nkeep\n\n")
        self.call("remove_specific_memory", {
            "category": "dups", "memory_content": "same", "is_global": False})
        payload = self.retrieved(self.call("retrieve_memories", {
            "category": "dups", "is_global": False}))
        self.assertEqual(payload, {"untagged": ["same", "keep"]})
        self.assertEqual(path.read_bytes(), b"same\n\nkeep\n\n")

    def test_remove_specific_memory_normalizes_crlf(self):
        self.local_dir.mkdir(parents=True)
        path = self.local_dir / "notes.txt"
        path.write_bytes(b"# tag\r\nline one\r\nline two\r\n\r\nkeep me\r\n\r\n")
        self.call("remove_specific_memory", {
            "category": "notes", "memory_content": "line one\r\nline two", "is_global": False})
        self.assertEqual(path.read_bytes(), b"keep me\n\n")
        self.call("remember_memory", {
            "category": "crlf", "data": "first\r\nsecond", "is_global": False})
        self.assertEqual((self.local_dir / "crlf.txt").read_bytes(), b"first\nsecond\n\n")
        payload = self.retrieved(self.call("retrieve_memories", {
            "category": "notes", "is_global": False}))
        self.assertEqual(payload, {"untagged": ["keep me"]})

    def test_untagged_leading_hash_and_embedded_blank_lines_stay_one_note(self):
        self.local_dir.mkdir(parents=True)
        (self.local_dir / "old.txt").write_bytes(b"# A saved heading\n\n")
        self.assertEqual(self.retrieved(self.call("retrieve_memories", {
            "category": "old", "is_global": False})), {"untagged": ["# A saved heading"]})
        self.call("remember_memory", {
            "category": "notes", "data": "# Heading\n\nBody line", "is_global": False})
        self.call("remember_memory", {
            "category": "notes", "data": "other", "is_global": False})
        self.call("remember_memory", {
            "category": "tagged", "data": "first\n\nsecond", "tags": ["tag"], "is_global": False})
        self.call("remember_memory", {
            "category": "edges", "data": "\nleading\n", "is_global": False})
        self.assertEqual(self.retrieved(self.call("retrieve_memories", {
            "category": "notes", "is_global": False})), {
            "untagged": ["# Heading", "", "Body line", "other"]})
        self.assertEqual(self.retrieved(self.call("retrieve_memories", {
            "category": "tagged", "is_global": False})), {"tag": ["first", "", "second"]})
        self.assertEqual(self.retrieved(self.call("retrieve_memories", {
            "category": "edges", "is_global": False})), {"untagged": ["", "leading", ""]})
        self.call("remove_specific_memory", {
            "category": "notes", "memory_content": "# Heading\n\nBody line", "is_global": False})
        self.assertEqual(self.retrieved(self.call("retrieve_memories", {
            "category": "notes", "is_global": False})), {"untagged": ["other"]})
        self.call("remove_specific_memory", {
            "category": "tagged", "memory_content": "first\n\nsecond", "is_global": False})
        self.assertEqual(self.retrieved(self.call("retrieve_memories", {
            "category": "tagged", "is_global": False})), {})

    def test_remove_specific_memory_keeps_legacy_format_of_other_entries(self):
        self.local_dir.mkdir(parents=True)
        path = self.local_dir / "legacy.txt"
        path.write_bytes(b"# alpha beta\nline one\nline two\n\nplain entry\n\n")
        self.call("remove_specific_memory", {
            "category": "legacy", "memory_content": "plain entry", "is_global": False})
        self.assertEqual(path.read_bytes(), b"# alpha beta\nline one\nline two\n\n")

    def test_instructions_long_line_does_not_hide_later_memories(self):
        self.global_dir.mkdir()
        long_line = "x" * (goose_memory.INSTRUCTION_MEMORY_LIMIT + 100)
        (self.global_dir / "a.txt").write_bytes(
            (long_line + "\n\nlater global\n\n").encode("utf-8"))
        (self.global_dir / "b.txt").write_bytes(b"later category\n\n")
        text = self.memory.instructions()
        self.assertIn("- later global\n", text)
        self.assertIn("- later category\n", text)
        self.assertIn(goose_memory.INSTRUCTION_NOTE, text)

    def test_instructions_preview_stop_never_silently_omits_categories(self):
        self.global_dir.mkdir()
        for index in range(goose_memory.INSTRUCTION_CATEGORY_LIMIT + 1):
            header = "# " + "t" * 2000
            (self.global_dir / f"cat{index:02d}.txt").write_bytes(
                (header + f"\ntiny {index}\n\n").encode("utf-8"))
        text = self.memory.instructions()
        self.assertIn("Additional global memories", text)
        self.assertIn("tiny 19", text)
        self.assertNotIn(f"tiny {goose_memory.INSTRUCTION_CATEGORY_LIMIT}", text)

    def test_hardlink_guard_applies_to_category_removal_and_wildcard(self):
        self.local_dir.mkdir(parents=True)
        one = self.local_dir / "one.txt"
        one.write_bytes(b"one\n\n")
        try:
            os.link(one, self.root / "alias.txt")
        except OSError:
            self.skipTest("Hard links are unavailable.")
        with self.assertRaises(ValueError):
            self.call("remove_memory_category", {"category": "one", "is_global": False})
        self.assertEqual(one.read_bytes(), b"one\n\n")
        with self.assertRaises(ValueError):
            self.call("remember_memory", {
                "category": "one", "data": "new", "is_global": False})
        self.assertEqual(one.read_bytes(), b"one\n\n")
        with self.assertRaises(ValueError):
            self.call("remove_specific_memory", {
                "category": "one", "memory_content": "one", "is_global": False})
        self.assertEqual(one.read_bytes(), b"one\n\n")
        two = self.local_dir / "two.txt"
        two.write_bytes(b"two\n\n")
        with self.assertRaises(ValueError):
            self.call("remove_memory_category", {"category": "*", "is_global": False})
        self.assertEqual(one.read_bytes(), b"one\n\n")
        self.assertEqual(two.read_bytes(), b"two\n\n")

    def test_remove_category_and_wildcard_only_delete_owned_text_files(self):
        self.local_dir.mkdir(parents=True)
        one = self.local_dir / "one.txt"
        two = self.local_dir / "two.txt"
        one.write_bytes(b"a\n\n")
        two.write_bytes(b"b\n\n")
        keep_md = self.local_dir / "notes.md"
        keep_md.write_bytes(b"keep\n")
        folder = self.local_dir / "folder.txt"
        folder.mkdir()
        (folder / "inner.txt").write_bytes(b"keep\n")
        sub = self.local_dir / "sub"
        sub.mkdir()
        result = self.call("remove_memory_category", {"category": "*", "is_global": False})
        self.assertEqual(self.text(result), "Cleared all memory local categories")
        self.assertFalse(one.exists())
        self.assertFalse(two.exists())
        self.assertTrue(self.local_dir.is_dir())
        self.assertEqual(keep_md.read_bytes(), b"keep\n")
        self.assertTrue(folder.is_dir())
        self.assertEqual((folder / "inner.txt").read_bytes(), b"keep\n")
        self.assertTrue(sub.is_dir())
        three = self.local_dir / "three.txt"
        three.write_bytes(b"c\n\n")
        result = self.call("remove_memory_category", {"category": "three", "is_global": False})
        self.assertEqual(self.text(result), "Cleared memories in category: three")
        self.assertFalse(three.exists())
        with self.assertRaises(ValueError):
            self.call("remove_memory_category", {"category": "folder", "is_global": False})
        self.assertTrue(folder.is_dir())
        self.assertEqual((folder / "inner.txt").read_bytes(), b"keep\n")
        result = self.call("remove_memory_category", {"category": "*", "is_global": True})
        self.assertEqual(self.text(result), "Cleared all memory global categories")
        self.assertFalse(self.global_dir.exists())

    def test_directory_at_category_path_is_not_deleted(self):
        self.local_dir.mkdir(parents=True)
        trap = self.local_dir / "trap.txt"
        trap.mkdir()
        with self.assertRaises(ValueError):
            self.call("retrieve_memories", {"category": "trap", "is_global": False})
        with self.assertRaises(ValueError):
            self.call("remove_specific_memory", {
                "category": "trap", "memory_content": "x", "is_global": False})
        with self.assertRaises(ValueError):
            self.call("remove_memory_category", {"category": "trap", "is_global": False})
        with self.assertRaises(ValueError):
            self.call("remember_memory", {
                "category": "trap", "data": "x", "is_global": False})
        self.assertTrue(trap.is_dir())

    def test_bad_and_oversized_memory_files_fail_safely(self):
        self.local_dir.mkdir(parents=True)
        bad = self.local_dir / "bad.txt"
        bad.write_bytes(b"\xff\xfe")
        huge = self.local_dir / "huge.txt"
        huge.write_bytes(b"x" * (goose_memory.MAX_FILE_BYTES + 1))
        good = self.local_dir / "good.txt"
        good.write_bytes(b"ok\n\n")
        with self.assertRaises(ValueError):
            self.call("retrieve_memories", {"category": "bad", "is_global": False})
        with self.assertRaises(ValueError):
            self.call("retrieve_memories", {"category": "huge", "is_global": False})
        with self.assertRaises(ValueError):
            self.call("remember_memory", {
                "category": "bad", "data": "new", "is_global": False})
        payload = self.retrieved(self.call("retrieve_memories", {
            "category": "*", "is_global": False}))
        self.assertEqual(payload, {"good": ["ok"]})

    def test_invalid_categories_and_arguments_raise(self):
        outside = self.root / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        invalid_categories = [
            "", "*", ".", "..", "../../../outside", "/tmp/outside", r"..\..\outside",
            r"C:\outside", "C:outside", "NUL", "con", "AUX.log", "COM1", "lpt9",
            "bad/name", r"bad\name", "bad:name", "bad*name", "bad?name",
            "trailing.", "trailing ",
        ]
        tools = [
            ("remember_memory", {"data": "x", "tags": [], "is_global": False}),
            ("retrieve_memories", {"is_global": False}),
            ("remove_specific_memory", {"memory_content": "x", "is_global": False}),
            ("remove_memory_category", {"is_global": False}),
        ]
        for category in invalid_categories:
            for tool, extra in tools:
                if tool in ("retrieve_memories", "remove_memory_category") and category == "*":
                    continue
                with self.subTest(category=category, tool=tool):
                    with self.assertRaises(ValueError):
                        self.memory.call(tool, {"category": category, **extra}, {})
        self.assertEqual(outside.read_text(encoding="utf-8"), "secret")
        self.assertFalse((self.workspace / ".goose").exists())
        invalid_calls = [
            ("remember_memory", {"category": "x", "data": "", "is_global": False}),
            ("remember_memory", {"category": "x", "data": 1, "is_global": False}),
            ("remember_memory", {"category": "x", "data": "y", "is_global": 1}),
            ("remember_memory", {"category": "x", "data": "y", "tags": "tag", "is_global": False}),
            ("remember_memory", {"category": "x", "data": "y", "tags": ["bad tag"], "is_global": False}),
            ("remember_memory", {"category": "x", "data": "y", "tags": [1], "is_global": False}),
            ("remember_memory", {"category": "x", "data": "y", "is_global": False, "extra": 1}),
            ("remember_memory", {"category": "x", "is_global": False}),
            ("remove_specific_memory", {"category": "x", "memory_content": "", "is_global": False}),
            ("retrieve_memories", {"category": "x"}),
            ("retrieve_memories", {"category": "x", "is_global": "no"}),
            ("unknown_tool", {}),
        ]
        for tool, arguments in invalid_calls:
            with self.subTest(tool=tool, arguments=arguments):
                with self.assertRaises(ValueError):
                    self.memory.call(tool, arguments, {})
        with self.assertRaises(ValueError):
            self.memory.call("retrieve_memories", [], {})

    def test_safe_category_names_and_meta_workspace_is_ignored(self):
        other = self.root / "other-workspace"
        other.mkdir()
        result = self.call("remember_memory", {
            "category": "project notes_2026", "data": "safe", "is_global": False},
            {"agent-working-dir": str(other)})
        self.assertEqual(self.text(result), "Stored memory in category: project notes_2026")
        path = self.local_dir / "project notes_2026.txt"
        self.assertTrue(path.is_file())
        self.assertFalse((other / ".goose").exists())
        payload = self.retrieved(self.call("retrieve_memories", {
            "category": "project notes_2026", "is_global": False}))
        self.assertEqual(payload, {"untagged": ["safe"]})

    def test_append_preserves_readable_category_on_overflow(self):
        self.local_dir.mkdir(parents=True)
        path = self.local_dir / "large.txt"
        original = b"x" * goose_memory.MAX_FILE_BYTES
        path.write_bytes(original)
        with self.assertRaises(ValueError):
            self.call("remember_memory", {"category": "large", "data": "extra", "is_global": False})
        self.assertEqual(path.read_bytes(), original)

    def test_reparse_memory_path_is_refused(self):
        outside = self.root / "outside-dir"
        outside.mkdir()
        link = self.workspace / ".goose" / "memory"
        link.parent.mkdir()
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            if os.name != "nt":
                self.skipTest("Directory symlinks are unavailable.")
            import _winapi
            _winapi.CreateJunction(str(outside), str(link))
        with self.assertRaises(ValueError):
            self.call("remember_memory", {
                "category": "x", "data": "y", "is_global": False})
        self.assertFalse((outside / "x.txt").exists())


if __name__ == "__main__":
    unittest.main()
