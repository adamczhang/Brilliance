#!/usr/bin/env python3
"""Exercise the known-issue schema and the public evidence links in TROUBLESHOOTING.md, --release's
placeholder rule, and win/PLUGINS.md's ABI numbers against the authoritative headers."""
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "win" / "tools"))
import docs_check


HEADER = (
    "# Fixture\n"
    "\n"
    "## Known issues\n"
    "\n"
    "One table tracks support limits.\n"
    "\n"
    "| Issue or limit | Owner | Evidence | Status | Next check |\n"
    "|---|---|---|---|---|\n"
)
ROW = ["GPU stop", "Windows lifecycle", "[Stop record](#record)", "open", "Run the stop matrix"]


def findings(*rows):
    text = HEADER + "".join("| " + " | ".join(row) + " |\n" for row in rows)
    return validate(text + "\n### Record\n")


def validate(text):
    report = docs_check.Report()
    docs_check.check_known_issues(enumerate(text.splitlines(), 1), report)
    return report.errors


class KnownIssuesTest(unittest.TestCase):
    def test_open_row_needs_an_outstanding_check(self):
        for resolution in ("Fixed in 0.4.2", "Fixed: retested"):
            self.assertTrue(findings(ROW[:-1] + [resolution]))

    def test_valid_rows(self):
        rows = [
            ROW,
            ["A \\| B", "Packaging", "[Walkthrough](PREVIEW.md#quick-start)", "preview", "Unpack"],
            ["Audio", "HTTP", "[Vendor record](https://example.com/record)", "not supported", "Run route tests"],
            ["TP2 parity", "DeepSeek numerics", "[Trace](#record)", "explained", "Keep the fixture"],
        ]
        self.assertEqual(findings(*rows), [])

    def test_each_required_field(self):
        for index, field in enumerate(("Owner", "Evidence", "Status", "Next check"), 1):
            with self.subTest(field=field):
                incomplete = ROW.copy()
                incomplete[index] = ""
                self.assertIn(f"win/TROUBLESHOOTING.md:10: known issue is missing {field}", findings(ROW, incomplete))

    def test_invalid_values(self):
        for evidence in ("pending", "[No target](#)", "[Email](mailto:record-at-example.invalid)"):
            with self.subTest(evidence=evidence):
                row = ROW[:2] + [evidence] + ROW[3:]
                self.assertIn("Evidence must include a Markdown link", findings(row)[0])
        row = ROW[:3] + ["closed"] + ROW[4:]
        self.assertIn("Status must be open, preview, not supported, or explained", findings(row)[0])
        self.assertIn("missing Next check", findings(ROW[:4] + ["<!-- pending -->"])[0])

    def test_missing_or_malformed_table(self):
        self.assertIn("missing Known issues section", validate("# Fixture\n")[0])
        self.assertIn("must have columns", validate(HEADER.replace("Next check", "Notes"))[0])
        self.assertIn("missing its Markdown separator", validate(HEADER.replace("|---|", "| |"))[0])
        self.assertIn("has no entries", findings()[0])
        self.assertIn("must have 5 columns", findings(ROW[:-1])[0])

    def test_disconnected_row(self):
        text = HEADER + "| " + " | ".join(ROW) + " |\n\n| incomplete |\n"
        self.assertIn("row is outside the table", validate(text)[0])

    def test_repository_table(self):
        path = ROOT / docs_check.KNOWN_ISSUES_DOC
        self.assertEqual(validate(path.read_text(encoding="utf-8")), [])

    def test_shipped_evidence_links(self):
        report = docs_check.Report()
        docs_check.check_link(ROOT, "win/SUPPORT.md", 1, "#known-issues", report)
        docs_check.check_link(ROOT, "win/SUPPORT.md", 2, "PREVIEW.md#quick-start", report)
        self.assertEqual(report.errors + report.warnings, [])
        docs_check.check_link(ROOT, "win/SUPPORT.md", 3, "../README.md", report)
        self.assertIn("does not resolve to the same document in the package", report.warnings[0])


class OfflineGuideTest(unittest.TestCase):
    def findings(self, doc, line):
        report = docs_check.Report()
        match = docs_check.LINK_RE.search(line)
        self.assertIsNotNone(match)
        docs_check.check_link(ROOT, doc, 1, match.group(1), report, line=line)
        return report.errors + report.warnings

    def test_prefer_shared_relative_links(self):
        self.assertEqual(self.findings("win/PREVIEW.md", "[Models](SUPPORT.md)"), [])
        link = f"[Models online]({docs_check.SOURCE_LINK}win/SUPPORT.md)"
        self.assertIn("use a relative link", self.findings("win/PREVIEW.md", "`docs/SUPPORT.md` " + link)[0])

    def test_edition_specific_guides(self):
        self.assertIn("unavailable in Server", self.findings("win/PREVIEW.md", "[Desktop](DASHBOARD.md)")[0])
        self.assertEqual(self.findings("win/rdna4/VALIDATE-GFX1200.md", "[Kit](VALIDATE-RDNA4.md)"), [])
        link = f"[Desktop online]({docs_check.SOURCE_LINK}win/DASHBOARD.md)"
        self.assertEqual(self.findings("win/PREVIEW.md", "Full includes `docs\\DASHBOARD.md`. " + link), [])
        self.assertIn("offline path", self.findings("win/PREVIEW.md", link)[0])

    def test_cross_directory_links_need_the_exact_path_and_heading(self):
        local = self.findings("win/SUPPORT.md", "[Reference](../REFERENCE.md)")
        self.assertIn("would miss docs/REFERENCE.md", local[0])
        link = f"[Known issues online]({docs_check.SOURCE_LINK}win/TROUBLESHOOTING.md#known-issues)"
        line = "`docs/TROUBLESHOOTING.md` " + link
        self.assertEqual(self.findings("REFERENCE.md", line), [])
        self.assertIn("offline path", self.findings("REFERENCE.md", line.replace("docs/", "win/"))[0])
        self.assertIn("label the online link", self.findings("REFERENCE.md", line.replace(" online", ""))[0])
        self.assertIn("no heading", self.findings("REFERENCE.md", line.replace("#known-issues", "#missing"))[0])


class ReleaseConsistencyTest(unittest.TestCase):
    def test_documentation_entry_points(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        intro = readme.split("# Brilliance 3", 1)[0]
        self.assertTrue(intro.startswith("![Brilliance](docs/img/banner.png)"))
        for image, anchor in (("contributors", "contributors"),
                              ("radiance-devs", "radiance-and-plugin-developers")):
            name = f"docs/img/{image}.svg"
            self.assertIn(f'<a href="#{anchor}"><img src="{name}"', intro)
            self.assertTrue((ROOT / name).is_file())
            self.assertIn(anchor, docs_check.anchors(ROOT / "README.md"))
        guides = {"Desktop": "DASHBOARD", "Server": "SERVER", "Models": "SUPPORT",
                  "Performance": "PERFORMANCE", "Reference": "REFERENCE",
                  "Troubleshooting": "TROUBLESHOOTING"}
        start = readme.split("## Documentation\n", 1)[1].split("\n## ", 1)[0]
        for title, name in guides.items():
            source = ("" if name == "REFERENCE" else "win/") + name + ".md"
            self.assertIn(f"[{title}]({source})", start)
            self.assertEqual(docs_check.PACKAGE_DOC_PATHS[source], f"docs/{name}.md")
        for edition in ("", "-server", "-desktop"):
            text = (ROOT / f"win/app/README{edition}.txt").read_text(encoding="utf-8")
            for name in guides.values():
                with self.subTest(edition=edition, guide=name):
                    self.assertEqual(f"docs\\{name}.md" in text,
                                     edition != "-server" or name != "DASHBOARD")

    def test_table_width_ignores_escaped_pipes_and_code_blocks(self):
        table = "| A | B |\n|---|---|\n| a \\| b | c |\n| a | b | c |\n"
        report = docs_check.Report()
        docs_check.check_table_widths("guide.md", enumerate((table + "```\n" + table + "```").splitlines(), 1), report)
        self.assertEqual(report.errors, ["guide.md:4: table has 3 columns, expected 2"])

    def test_sizing_table_follows_profile(self):
        profile = "    max-model-len: 8192\n    max-num-batched-tokens: 512\n    weights-disk-tier: true"
        table = ("| Profile | Context tokens | Batch tokens | Disk tier |\n"
                 "|---|---:|---:|---|\n| `example` | 8,192 | 512 | On |\n")
        for before, after in (("8192", "32768"), ("512", "1024"), ("true", "false"), ("true", "true")):
            with self.subTest(after=after):
                report = docs_check.Report()
                docs_check.check_profile_examples(enumerate(table.splitlines(), 1),
                                                  {"example": profile.replace(before, after)}, report)
                self.assertEqual(bool(report.errors), before != after)

    def test_plugin_inventory(self):
        report = docs_check.Report()
        docs_check.check_plugin_notices("ktq\tdll\tgfx12\thome\troot\tkernels\ta.dll b.dll",
                                        "a.dll and obsolete_b.dll", report)
        self.assertEqual(len(report.errors), 1)
        self.assertIn("b.dll", report.errors[0])

    def test_recommendations_ignore_alternatives(self):
        preview = "\n## Supported models\n| `one` (1, recommended) |\n| `two` (1, preview) |"
        report = docs_check.Report()
        docs_check.check_recommendations(preview, [{"recommended": "one"}], report)
        self.assertFalse(report.errors)
        docs_check.check_recommendations(preview, [{"recommended": "two"}], report)
        self.assertTrue(report.errors)

    def test_bundle_version_is_distinct_from_history_and_next(self):
        report = docs_check.Report()
        support = "Upgraded from `ktq-2.12.0-r0.7.4`\n| radiance-ktq (`ktq-2.13.0-r0.7.8`) |"
        docs_check.check_ktq_versions(support, {"NOTICE": "ktq-2.13.0-r0.7.8-next",
                                               "index": "ktq-2.13.0-r0.7.8"}, report)
        self.assertEqual(report.errors, ["NOTICE: missing current KTQ tag ktq-2.13.0-r0.7.8"])


class ReleasePlaceholderTest(unittest.TestCase):
    """docs_check --release refuses <!-- FILL --> placeholders (release step 2: the docs are final)."""

    def errors(self, text):
        report = docs_check.Report()
        docs_check.check_release_placeholders("README.md", enumerate(text.splitlines(), 1), report)
        return report.errors

    def test_fill_refused(self):
        errs = self.errors("| a | b |\n| Qwen | about 86 | <!-- FILL: c8 from the speed card --> |\n")
        self.assertEqual(len(errs), 1)
        self.assertIn("README.md:2: placeholder left for the release", errs[0])
        self.assertEqual(len(self.errors("x <!--FILL--> y\n")), 1)

    def test_other_comments_allowed(self):
        self.assertEqual(self.errors("<!-- pending -->\n<!-- a note -->\nFILLED in\n"), [])


class PluginAbiTest(unittest.TestCase):
    """win/PLUGINS.md's current ABI numbers come from abi/rad_abi.h and abi/brl_plugin_sdk.h
    (r2 architecture review finding 4: the contributor checklist named Radiance 50 and Brilliance
    SDK 1 while the headers and loader use 54 and 2). Historical fork bases stay labelled."""

    @staticmethod
    def header_define(root, rel, name):
        text = (root / rel).read_text(encoding="utf-8")
        match = re.search(r"(?m)^#define\s+%s\s+(\d+)u\b" % name, text)
        assert match, "%s does not define %s" % (rel, name)
        return int(match.group(1))

    @staticmethod
    def block(text, prefix):
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith(prefix))
        end = start + 1
        while end < len(lines) and lines[end].startswith("  "):
            end += 1
        return "\n".join(lines[start:end])

    @staticmethod
    def abi_findings(text, rad, sdk):
        """Every current ABI claim in the plugin guide must match the authoritative headers."""
        claims = (
            (re.compile(r"\bRadiance ABI\s+(\d+)\b"), (rad,), "Radiance ABI"),
            (re.compile(r"\bBrilliance SDK ABI\s+(\d+)\b"), (sdk,), "Brilliance SDK ABI"),
            (re.compile(r"\bBrilliance plugin ABI\s+(\d+)\b"), (sdk,), "Brilliance plugin ABI"),
            (re.compile(r"\bEven at ABI\s+(\d+)\b"), (rad,), "current ABI"),
            (re.compile(r"\bRadiance\s+(\d+),\s*Brilliance SDK\s+(\d+)\b"), (rad, sdk), "ABI pair"),
        )
        errors = []
        for n, line in enumerate(text.splitlines(), 1):
            for pattern, expected, label in claims:
                for match in pattern.finditer(line):
                    for i, want in enumerate(expected, 1):
                        got = int(match.group(i))
                        if got != want:
                            errors.append("win/PLUGINS.md:%d: %s %d disagrees with abi/ headers (%d)"
                                          % (n, label, got, want))
            # A bare "(ABI N)" is only allowed on a line naming the historical Radiance 2.9.0
            # fork base; current claims must cite the header instead of a number.
            for match in re.finditer(r"\(ABI\s+(\d+)\)", line):
                got = int(match.group(1))
                if not (got < rad and re.search(r"Radiance 2\.9\.0", line)):
                    errors.append("win/PLUGINS.md:%d: bare ABI %d; cite the header instead" % (n, got))
        return errors

    def test_abi_claims_against_headers(self):
        rad = self.header_define(ROOT, "abi/rad_abi.h", "RAD_ABI_VERSION")
        sdk = self.header_define(ROOT, "abi/brl_plugin_sdk.h", "BRL_PLUGIN_ABI_VERSION")
        self.assertGreater(rad, 0)
        self.assertGreater(sdk, 0)
        # A fixture proves the check catches the r2 stale checklist and wrong current numbers,
        # while leaving the labelled historical fork base alone.
        stale = ("- **ABI.** Radiance ABI %d is the source baseline. Windows requires Brilliance SDK ABI %d as well.\n"
                 "6. **ABI.** Build against this tree's `abi/` (Radiance %d, Brilliance SDK %d).\n"
                 "2. **ABI check.** Even at ABI %d, check the source contracts.\n"
                 "A fork of the whole engine, branched from Radiance 2.9.0's tree (ABI 50), with Code000's\n"
                 "A bare (ABI %d) here\n" % (rad - 4, sdk - 1, rad - 4, sdk - 1, rad - 4, rad - 4))
        self.assertEqual(len(self.abi_findings(stale, rad, sdk)), 6)
        good = ("- **ABI.** Radiance ABI %d is the source baseline. Windows requires Brilliance SDK ABI %d as well.\n"
                "6. **ABI.** Build against this tree's `abi/`: `RAD_ABI_VERSION` in `abi/rad_abi.h`.\n"
                "A fork of the whole engine at Radiance 2.9.0 (ABI 50) with updates\n"
                % (rad, sdk))
        self.assertEqual(self.abi_findings(good, rad, sdk), [])

        guide = (ROOT / "win/PLUGINS.md").read_text(encoding="utf-8")
        self.assertEqual(self.abi_findings(guide, rad, sdk), [])
        # The checklist points at the headers and the existing layout/record-size checks stay.
        contract = self.block(guide, "- **ABI.**")
        for token in ("brl_plugin_sdk_v1", "record sizes", "layout fingerprint",
                      "abi/rad_abi.h", "abi/brl_plugin_sdk.h"):
            self.assertIn(token, contract)
        checklist = self.block(guide, "6. **ABI.**")
        for token in ("abi/rad_abi.h", "RAD_ABI_VERSION", "abi/brl_plugin_sdk.h",
                      "BRL_PLUGIN_ABI_VERSION", "abi_layout_test", "loader's version check"):
            self.assertIn(token, checklist)
        self.assertNotIn("Radiance 50", checklist)
        self.assertNotIn("Brilliance SDK 1", checklist)


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(stream=sys.stdout, verbosity=2))
