"""Configuration knobs must reach consumers; no model, Drive or Telegram requests."""

import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import yaml
from pydantic import BaseModel, ValidationError

from indexer.summarizer import CodeSummarizer
from shared.config import (
    IndexerConfig,
    RetrievalConfig,
    ServiceEnvSettings,
    TelegramConfig,
    load_app_config,
)
from shared.contracts import GDriveSourceConfig, ModelEndpointConfig
from shared.llm import LLMClient, LLMUsage, StructuredOutputError
from syncer.sources.gdrive import GoogleDriveSource
from tg_bot.prompts import (
    build_answer_messages,
    build_judge_messages,
    build_query_plan_messages,
    build_triage_messages,
)
from tg_bot.rag import RAGPipeline, _rerank_document_text
from tg_bot.watcher import PassiveWatcher

ROOT = Path(__file__).resolve().parents[1]


def watcher(config, repository=None, clock=None):
    throttler = MagicMock()
    throttler.check_passive = AsyncMock(return_value=SimpleNamespace(allowed=True))
    return PassiveWatcher(
        config=config,
        retrieval_config=RetrievalConfig(),
        repository=repository or MagicMock(),
        rag=MagicMock(),
        llm=MagicMock(),
        throttler=throttler,
        shadow_handler=MagicMock(),
        reply_sender=MagicMock(),
        **({"clock": clock} if clock else {}),
    )


class ConfigurationTests(unittest.TestCase):
    def test_previous_defaults_preserved(self):
        retrieval, telegram, indexer = RetrievalConfig(), TelegramConfig(), IndexerConfig()
        self.assertEqual(retrieval.max_context_tokens, 6000)
        self.assertEqual(retrieval.history_message_max_chars, 500)
        self.assertEqual(retrieval.rerank_document_max_chars, 2400)
        self.assertEqual(retrieval.query_plan_max_tokens, 2048)
        self.assertEqual(retrieval.query_plan_parse_retries, 1)
        self.assertEqual(telegram.min_message_chars, 8)
        self.assertEqual(telegram.active_discussion_window_seconds, 60)
        self.assertEqual(telegram.watcher_batch_size, 10)
        self.assertEqual(telegram.judge_max_messages, 50)
        self.assertEqual(telegram.history_prune_interval_seconds, 3600)
        self.assertEqual(indexer.summary_max_code_chars, 12000)
        self.assertEqual(indexer.summary_max_output_tokens, 400)

    def test_template_documents_runtime_settings(self):
        raw = yaml.safe_load((ROOT / "config.example.yaml").read_text())
        for group, names in {
            "retrieval": [
                "max_context_tokens",
                "history_message_max_chars",
                "rerank_document_max_chars",
                "query_plan_max_tokens",
                "query_plan_parse_retries",
            ],
            "telegram": [
                "watcher_batch_size",
                "judge_max_messages",
                "min_message_chars",
                "active_discussion_window_seconds",
                "history_prune_interval_seconds",
            ],
            "indexer": ["summary_max_code_chars", "summary_max_output_tokens"],
        }.items():
            for name in names:
                with self.subTest(group=group, name=name):
                    self.assertIn(name, raw[group])
        load_app_config(ROOT / "config.example.yaml")

    def test_invalid_values_rejected(self):
        for model, kwargs in [
            (RetrievalConfig, {"max_context_tokens": 0}),
            (RetrievalConfig, {"query_plan_parse_retries": -1}),
            (RetrievalConfig, {"history_message_max_chars": 0}),
            (TelegramConfig, {"min_message_chars": 0}),
            (TelegramConfig, {"history_prune_interval_seconds": 0}),
            (IndexerConfig, {"summary_max_output_tokens": 0}),
        ]:
            with self.subTest(model=model, kwargs=kwargs), self.assertRaises(ValidationError):
                model(**kwargs)

    def test_invalid_model_budgets_rejected(self):
        for kwargs in (
            {"max_output_tokens": 0},
            {"max_retries": -1},
            {"structured_output_retries": -1},
            {"timeout_s": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                ModelEndpointConfig(model="test", base_url="https://example.invalid/v1", **kwargs)

    def test_empty_logging_env_keeps_yaml_defaults(self):
        env = ServiceEnvSettings(LOG_LEVEL="", JSON_LOGS="", TELEGRAM_SHADOW_CHAT_ID="")
        self.assertIsNone(env.log_level)
        self.assertIsNone(env.json_logs)
        self.assertIsNone(env.telegram_shadow_chat_id)
        cfg = load_app_config(ROOT / "config.example.yaml", env_overrides=env)
        self.assertEqual(cfg.runtime.log_level, "INFO")
        self.assertTrue(cfg.runtime.json_logs)

    def test_logging_env_can_override_yaml(self):
        env = ServiceEnvSettings(LOG_LEVEL="DEBUG", JSON_LOGS="false", QDRANT_TIMEOUT_S="77")
        cfg = load_app_config(ROOT / "config.example.yaml", env_overrides=env)
        self.assertEqual(cfg.runtime.log_level, "DEBUG")
        self.assertFalse(cfg.runtime.json_logs)
        self.assertEqual(env.qdrant_timeout_s, 77)

    def test_compose_forwards_only_relevant_environment_settings(self):
        services = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]
        for name in ("syncer", "indexer", "tg-bot"):
            self.assertEqual(services[name]["environment"]["LOG_LEVEL"], "${LOG_LEVEL:-}")
            self.assertEqual(services[name]["environment"]["JSON_LOGS"], "${JSON_LOGS:-}")
        self.assertNotIn("QDRANT_TIMEOUT_S", services["syncer"]["environment"])
        self.assertNotIn("TELEGRAM_BOT_TOKEN", services["indexer"]["environment"])
        for name in ("indexer", "tg-bot"):
            self.assertIn("QDRANT_TIMEOUT_S", services[name]["environment"])

    def test_rag_context_budget_comes_from_config(self):
        pipeline = RAGPipeline(
            qdrant=MagicMock(),
            collection_name="test",
            llm=MagicMock(),
            repository=MagicMock(),
            retrieval_config=RetrievalConfig(max_context_tokens=1234),
        )
        self.assertEqual(pipeline._max_context_tokens, 1234)

    def test_rerank_document_budget_applied(self):
        section = SimpleNamespace(
            title="Doc", heading_path=[], code_summary=None, content="x" * 500
        )
        self.assertEqual(len(_rerank_document_text(section, None, max_chars=80)), 80)

    def test_history_limit_applied_by_all_prompt_builders(self):
        history = [
            SimpleNamespace(
                message_id=1,
                username="user",
                user_id=2,
                is_bot=False,
                text="ABCDEFGHIDDEN_TAIL",
                created_at=datetime.now(UTC),
            )
        ]
        messages = [
            build_answer_messages("Q", [], recent_messages=history, max_history_message_chars=7),
            build_triage_messages("Q", history, [], max_history_message_chars=7),
            build_judge_messages(
                "Q", trigger_message_id=2, subsequent_messages=history, max_history_message_chars=7
            ),
            build_query_plan_messages("Q", history, max_history_message_chars=7),
        ]
        for message in messages:
            self.assertIn("ABCDEFG…", message[1]["content"])
            self.assertNotIn("HIDDEN_TAIL", message[1]["content"])

    def test_drive_retry_and_size_settings_applied_without_authentication(self):
        config = GDriveSourceConfig(
            root_folder_ids=["test"],
            max_retries=8,
            retry_base_delay_seconds=3,
            max_markdown_bytes=2048,
        )
        source = GoogleDriveSource(config)
        self.assertEqual(source._max_retries, 8)
        self.assertEqual(source._retry_base_delay, 3)
        self.assertEqual(source._max_markdown_bytes, 2048)


class ConsumerTests(unittest.IsolatedAsyncioTestCase):
    async def test_summary_budgets_applied(self):
        llm = MagicMock()
        llm.generate_text = AsyncMock(return_value="Summary")
        summarizer = CodeSummarizer(
            llm, config=IndexerConfig(summary_max_code_chars=100, summary_max_output_tokens=73)
        )
        await summarizer.summarize_code(
            title="test.py", language="python", folder_path="", code="x" * 150 + "HIDDEN_TAIL"
        )
        self.assertEqual(llm.generate_text.await_args.kwargs["max_tokens"], 73)
        self.assertNotIn("HIDDEN_TAIL", llm.generate_text.await_args.args[1][1]["content"])

    async def test_watcher_batch_size_used_for_both_claims(self):
        repository = MagicMock()
        repository.expire_overdue_questions = AsyncMock(return_value=0)
        repository.fetch_due_debouncing_questions = AsyncMock(return_value=[])
        repository.claim_due_waiting_questions = AsyncMock(return_value=[])
        obj = watcher(TelegramConfig(watcher_batch_size=7), repository)
        obj._maybe_prune_chat_history = AsyncMock()
        await obj.poll_once()
        repository.fetch_due_debouncing_questions.assert_awaited_once_with(limit=7)
        repository.claim_due_waiting_questions.assert_awaited_once_with(limit=7)

    async def test_history_prune_interval_used(self):
        now = [datetime(2026, 12, 17, tzinfo=UTC)]
        repository = MagicMock()
        repository.prune_old_chat_messages = AsyncMock(return_value=0)
        obj = watcher(TelegramConfig(history_prune_interval_seconds=30), repository, lambda: now[0])
        await obj._maybe_prune_chat_history()
        now[0] += timedelta(seconds=20)
        await obj._maybe_prune_chat_history()
        now[0] += timedelta(seconds=11)
        await obj._maybe_prune_chat_history()
        self.assertEqual(repository.prune_old_chat_messages.await_count, 2)

    async def test_judge_message_limit_used(self):
        now = datetime.now(UTC)
        repository = MagicMock()
        repository.fetch_messages_after = AsyncMock(side_effect=RuntimeError("stop after read"))
        obj = watcher(
            TelegramConfig(
                judge_max_messages=17,
                allowed_chat_ids=[-1001],
                bindings=[{"chat_id": -1001, "thread_id": 60, "kb_id": "default"}],
            ),
            repository,
            lambda: now,
        )
        question = SimpleNamespace(
            kb_id="default",
            id=1,
            chat_id=-1001,
            thread_id=60,
            trigger_message_id=73,
            user_id=2,
            expires_at=now + timedelta(hours=1),
        )
        with self.assertRaises(RuntimeError):
            await obj._process_due_question(question, now)
        self.assertEqual(repository.fetch_messages_after.await_args.kwargs["limit"], 17)

    async def test_watcher_intake_and_activity_limits_used(self):
        obj = watcher(TelegramConfig(min_message_chars=100, active_discussion_window_seconds=7))
        self.assertEqual(obj._min_message_chars, 100)
        self.assertEqual(obj._active_discussion_window_seconds, 7)


class TinyResult(BaseModel):
    value: int


class ModelBudgetTests(unittest.IsolatedAsyncioTestCase):
    def client(self, cap=None, json_retries=2):
        config = load_app_config(ROOT / "config.example.yaml").llm
        config = config.model_copy(
            update={
                "answer": config.answer.model_copy(
                    update={
                        "max_output_tokens": cap,
                        "structured_output_retries": json_retries,
                    }
                )
            }
        )
        return LLMClient(config)

    async def test_role_token_cap_also_bounds_explicit_request_budget(self):
        for cap, requested, expected in [
            (None, None, None),
            (50, None, 50),
            (50, 100, 50),
            (100, 50, 50),
        ]:
            with self.subTest(cap=cap, requested=requested):
                client = self.client(cap)
                response = SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))], usage=None
                )
                sdk = MagicMock()
                sdk.chat.completions.create = AsyncMock(return_value=response)
                with patch.object(client, "_get_client", return_value=sdk):
                    await client._chat_complete("answer", [], max_tokens=requested)
                kwargs = sdk.chat.completions.create.await_args.kwargs
                self.assertEqual(kwargs.get("max_tokens"), expected)

    async def test_structured_retry_setting_used(self):
        usage = LLMUsage(model="test", provider="openai_compatible")
        client = self.client(json_retries=0)
        client._chat_complete = AsyncMock(return_value=("invalid JSON", usage))
        with self.assertRaises(StructuredOutputError):
            await client.generate_structured_with_usage("answer", [], TinyResult)
        self.assertEqual(client._chat_complete.await_count, 1)

    async def test_explicit_json_retry_budget_overrides_role_default(self):
        usage = LLMUsage(model="test", provider="openai_compatible")
        client = self.client(json_retries=0)
        client._chat_complete = AsyncMock(side_effect=[("invalid", usage), ('{"value":1}', usage)])
        result = await client.generate_structured_with_usage(
            "answer", [], TinyResult, max_parse_retries=1
        )
        self.assertEqual(result.value.value, 1)
        self.assertEqual(client._chat_complete.await_count, 2)


if __name__ == "__main__":
    unittest.main()
