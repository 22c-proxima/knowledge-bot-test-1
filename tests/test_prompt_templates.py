"""Prompts must be packaged resources, not documents in the knowledge corpus."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from indexer.summarizer import _SYSTEM_PROMPT
from shared.prompts import load_prompt
from tg_bot.prompts import build_answer_messages, build_judge_messages, build_triage_messages


class PromptTemplateTests(unittest.TestCase):
    def test_fast_and_passive_share_rules_but_differ_in_mode(self):
        fast = build_answer_messages("Вопрос", [], mode="fast")[0]["content"]
        passive = build_answer_messages("Вопрос", [], mode="passive")[0]["content"]
        for text in (fast, passive):
            self.assertIn("Не вводи новые объекты сравнения", text)
            self.assertIn("Оценочные слова", text)
            self.assertIn("Составные вопросы", text)
        self.assertNotEqual(fast, passive)

    def test_triage_and_judge_templates_loaded(self):
        self.assertIn("составном вопросе", build_triage_messages("Вопрос", [], [])[0]["content"])
        self.assertIn(
            "already_answered",
            build_judge_messages("Вопрос", trigger_message_id=1, subsequent_messages=[])[0][
                "content"
            ],
        )

    def test_indexer_uses_its_own_template(self):
        self.assertEqual(_SYSTEM_PROMPT, load_prompt("indexer", "code_summary.md"))

    def test_no_path_traversal(self):
        for name in ("../secret.md", "/secret.md", "a\\secret.md", "file.py"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_prompt("tg_bot", name)

    def test_empty_required_template_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "prompt_templates").mkdir()
            (root / "prompt_templates/empty.md").write_text("")
            with patch("shared.prompts.files", return_value=root), self.assertRaises(ValueError):
                load_prompt("test_empty_prompt", "empty.md")


if __name__ == "__main__":
    unittest.main()
