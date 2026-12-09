import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from helpdesk.assistant import section_context
from helpdesk.chunk import build_chunks, markdown_sections


class WordTokenizer:
    def encode(self, text):
        return SimpleNamespace(ids=text.split())


class ChunkingTests(unittest.TestCase):
    def test_markdown_boundaries_and_line_ranges(self):
        text = "# Handbook\r\n\r\nIntroduction.\r\n\r\n## Setup\r\n\r\n```markdown\r\n## Example in a fence\r\n```\r\n\r\n## Checklist\r\n\r\n1. First step\r\n2. Second step\r\n"
        title, sections = markdown_sections(text, "fallback")
        self.assertEqual(title, "Handbook")
        self.assertEqual([section for section, _ in sections], [
            {"heading": "Handbook", "start_line": 1, "end_line": 3},
            {"heading": "Setup", "start_line": 5, "end_line": 9},
            {"heading": "Checklist", "start_line": 11, "end_line": 14},
        ])
        self.assertIn("## Example in a fence", sections[1][1])
        self.assertTrue(sections[2][1].endswith("1. First step\n2. Second step"))

    def test_sections_keep_the_original_text_and_citations(self):
        original = (
            "# Device\n\n## Configure remote gateway\n\nConfigure the remote gateway.\n\n \n"
            "## Verify remote gateway\n\nVerify the remote gateway.\n\n"
            "## Lunch menu\n\n| Food | Cost |\n| --- | --- |\n| Soup | 4 |\n"
        )
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "device.md").write_text(original, encoding="utf-8")
            chunks = build_chunks(root, WordTokenizer(), 100)
            self.assertEqual(chunks, build_chunks(root, WordTokenizer(), 100))
            self.assertEqual([chunk["id"] for chunk in chunks], ["device-01", "device-02", "device-03"])
            self.assertEqual(chunks[0]["content"], "## Configure remote gateway\n\nConfigure the remote gateway.")
            self.assertIn("| Soup | 4 |", chunks[2]["content"])
            matches = {
                "ids": [[chunk["id"] for chunk in chunks]],
                "documents": [[chunk["content"] for chunk in chunks]],
                "metadatas": [[
                    {**chunk["source"], "sections": json.dumps(chunk["source"]["sections"])}
                    for chunk in chunks
                ]],
            }
            context, citations = section_context(matches)
        self.assertEqual(len(context), 3)
        self.assertTrue(citations["device-02:1"].endswith("Verify remote gateway | lines 8-10"))

    def test_splitter_preserves_indented_fences_rules_and_tab_headings(self):
        text = (
            "# Note\n\n## Example\n\n  ````markdown\n```\n## Literal heading\n  ````\n"
            "\n---\n\n##\tReal heading\n\nIndented text.  \n"
        )
        _, sections = markdown_sections(text, "fallback")
        self.assertEqual([section for section, _ in sections], [
            {"heading": "Example", "start_line": 3, "end_line": 10},
            {"heading": "Real heading", "start_line": 12, "end_line": 14},
        ])
        self.assertIn("## Literal heading", sections[0][1])
        self.assertTrue(sections[0][1].endswith("---"))
        self.assertTrue(sections[1][1].endswith("Indented text.  "))

    def test_token_budget_counts_title_and_keeps_sections_whole(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "notes.md"
            path.write_text("# Remote Device Title\n\n## Instructions\n\nConfigure the remote gateway.", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exceeds the 8-token embedding limit"):
                build_chunks(root, WordTokenizer(), 8)
            self.assertEqual(len(build_chunks(root, WordTokenizer(), 9)), 1)

    def test_snapshot_reflects_added_modified_and_removed_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "notes.md"
            path.write_text("# Notes\n\n## Setup\n\nOriginal instructions.", encoding="utf-8")
            self.assertEqual([row["id"] for row in build_chunks(root, WordTokenizer(), 100)], ["notes-01"])
            (root / "nested").mkdir()
            (root / "nested" / "notes.md").write_text("New titleless note.", encoding="utf-8")
            path.write_text("# Notes\n\n## Setup\n\nModified instructions.", encoding="utf-8")
            chunks = build_chunks(root, WordTokenizer(), 100)
            self.assertEqual([row["id"] for row in chunks], ["nested/notes-01", "notes-01"])
            self.assertIn("Modified instructions.", chunks[1]["content"])
            path.unlink()
            self.assertEqual([row["id"] for row in build_chunks(root, WordTokenizer(), 100)], ["nested/notes-01"])


if __name__ == "__main__":
    unittest.main()
