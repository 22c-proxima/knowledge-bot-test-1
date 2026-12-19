"""No-network regression tests for query planning, coverage, budgets and fast-path gates."""

import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import NAMESPACE_DNS, uuid5

from aiogram.enums import ChatType
from aiogram.types import Chat, Message, User
from pydantic import ValidationError

from shared.config import RetrievalConfig, TelegramConfig
from shared.contracts import DocKind, RetrievedContext
from shared.llm import LLMResult, LLMUsage
from tg_bot.handlers import BotHandlers
from tg_bot.query_planner import QueryPlan, is_compound_question
from tg_bot.rag import RAGPipeline, RetrievalResult, _merge_context_groups

QUESTION = "Насколько Титан больше Луны? А насколько холоднее?"
QUERIES = ["Диаметр Титана", "Диаметр Луны", "Температура Титана", "Температура Луны"]
USAGE = LLMUsage(model="test", provider="openai_compatible", total_tokens=10)


def context(name, content="Подтверждённые сведения"):
    return RetrievedContext(
        doc_id=name,
        section_id=uuid5(NAMESPACE_DNS, name),
        title=name,
        heading_path=[],
        doc_kind=DocKind.MARKDOWN,
        content=content,
        score=0.5,
    )


def result(name, score=0.7):
    return RetrievalResult(contexts=[context(name)], top_dense_score=score, gating_score=score)


class PlanningSignalTests(unittest.TestCase):
    def test_two_questions(self):
        self.assertTrue(is_compound_question(QUESTION))

    def test_conjoined_questions(self):
        self.assertTrue(is_compound_question("Как установить и где настроить сервис?"))

    def test_repeated_punctuation_is_not_two_questions(self):
        self.assertFalse(is_compound_question("Когда на Марсе яблони зацветут???"))

    def test_plan_rejects_empty_and_overlong_queries(self):
        for queries in ([" ", "что-то"], ["a" * 501, "что-то"], ["x"] * 7):
            with self.subTest(queries=queries), self.assertRaises(ValidationError):
                QueryPlan(queries=queries)

    def test_merge_deduplicates_and_preserves_facets(self):
        a, b, c = context("a"), context("b"), context("c")
        merged = _merge_context_groups([[a, b], [a, c]], limit=3, max_context_tokens=100)
        self.assertEqual([ctx.doc_id for ctx in merged], ["a", "b", "c"])

    def test_merge_reserves_budget_for_every_facet(self):
        groups = [[context(str(i), "x" * 1000)] for i in range(4)]
        merged = _merge_context_groups(groups, limit=4, max_context_tokens=100)
        self.assertEqual(len(merged), 4)
        self.assertLessEqual(sum(len(ctx.content) for ctx in merged), 400)


class CompoundRetrievalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.llm = MagicMock()
        self.llm.embed_texts = AsyncMock(return_value=[[1.0]] * 4)
        self.llm.generate_structured_with_usage = AsyncMock(
            return_value=LLMResult(value=QueryPlan(queries=QUERIES), usage=USAGE)
        )
        self.pipeline = RAGPipeline(
            qdrant=MagicMock(),
            collection_name="test",
            llm=self.llm,
            repository=MagicMock(),
            retrieval_config=RetrievalConfig(),
        )
        self.pipeline._retrieve_single = AsyncMock(
            side_effect=[
                result("original"),
                *(result(query) for query in QUERIES),
            ]
        )

    async def test_compound_covers_both_entities_and_properties(self):
        history = [
            SimpleNamespace(
                message_id=10,
                username="tester",
                user_id=1,
                is_bot=False,
                text="Сравниваем Титан и Луну",
                created_at=datetime.now(UTC),
            )
        ]
        retrieval = await self.pipeline.retrieve(QUESTION, recent_messages=history)
        self.assertEqual([ctx.doc_id for ctx in retrieval.contexts][:4], QUERIES)
        self.llm.embed_texts.assert_awaited_once_with(QUERIES)
        self.assertEqual(retrieval.search_queries, [QUESTION, *QUERIES])
        self.assertEqual(retrieval.planning_usage_dict()["query_planning"]["total_tokens"], 10)
        messages = self.llm.generate_structured_with_usage.await_args.args[1]
        self.assertIn("Сравниваем Титан и Луну", messages[1]["content"])

    async def test_configured_planning_budgets_are_used(self):
        self.pipeline._retrieval_config = RetrievalConfig(
            query_plan_max_tokens=333, query_plan_parse_retries=0
        )
        await self.pipeline.retrieve(QUESTION)
        kwargs = self.llm.generate_structured_with_usage.await_args.kwargs
        self.assertEqual(kwargs["max_tokens"], 333)
        self.assertEqual(kwargs["max_parse_retries"], 0)

    async def test_simple_question_does_not_call_planner(self):
        await self.pipeline.retrieve("Каковы размеры Титана?")
        self.llm.generate_structured_with_usage.assert_not_awaited()
        self.llm.embed_texts.assert_not_awaited()

    async def test_below_initial_gate_never_calls_planner(self):
        self.pipeline._retrieve_single = AsyncMock(return_value=result("irrelevant", 0.2))
        retrieval = await self.pipeline.retrieve(QUESTION)
        self.assertFalse(self.pipeline.is_relevant(retrieval))
        self.llm.generate_structured_with_usage.assert_not_awaited()

    async def test_empty_initial_result_never_calls_planner(self):
        self.pipeline._retrieve_single = AsyncMock(return_value=RetrievalResult())
        await self.pipeline.retrieve(QUESTION)
        self.llm.generate_structured_with_usage.assert_not_awaited()

    async def test_planning_failure_keeps_original_results(self):
        self.llm.generate_structured_with_usage.side_effect = ValueError("invalid JSON")
        retrieval = await self.pipeline.retrieve(QUESTION)
        self.assertEqual([ctx.doc_id for ctx in retrieval.contexts], ["original"])
        self.llm.embed_texts.assert_not_awaited()

    async def test_missing_embedding_keeps_original_and_usage(self):
        self.llm.embed_texts.return_value = []
        retrieval = await self.pipeline.retrieve(QUESTION)
        self.assertEqual([ctx.doc_id for ctx in retrieval.contexts], ["original"])
        self.assertEqual(retrieval.planning_usage, USAGE)

    async def test_one_failed_subquery_does_not_discard_other_facets(self):
        self.pipeline._retrieve_single.side_effect = [
            result("original"),
            result(QUERIES[0]),
            ValueError("DB timeout"),
            result(QUERIES[2]),
            result(QUERIES[3]),
        ]
        retrieval = await self.pipeline.retrieve(QUESTION)
        self.assertIn(QUERIES[3], [ctx.doc_id for ctx in retrieval.contexts])
        self.assertIsNone(retrieval.query_scores[2])

    async def test_irrelevant_subquery_is_not_added(self):
        self.pipeline._retrieve_single.side_effect = [
            result("original"),
            result("unrelated", 0.1),
            *(result(query) for query in QUERIES[1:]),
        ]
        retrieval = await self.pipeline.retrieve(QUESTION)
        self.assertNotIn("unrelated", [ctx.doc_id for ctx in retrieval.contexts])

    async def test_config_can_disable_planning(self):
        self.pipeline._retrieval_config = RetrievalConfig(decompose_questions=False)
        await self.pipeline.retrieve(QUESTION)
        self.llm.generate_structured_with_usage.assert_not_awaited()

    async def test_query_count_is_bounded_by_context_slots(self):
        self.pipeline._retrieval_config = RetrievalConfig(final_top_n=2)
        self.llm.embed_texts.return_value = [[1.0], [2.0]]
        retrieval = await self.pipeline.retrieve(QUESTION)
        self.llm.embed_texts.assert_awaited_once_with(QUERIES[:2])
        self.assertEqual(len(retrieval.contexts), 2)


class DirectGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_off_topic_direct_request_gets_short_reply_without_generation(self):
        repository = MagicMock()
        repository.fetch_recent_messages = AsyncMock(return_value=[])
        throttler = MagicMock()
        throttler.check_fast_path = AsyncMock(return_value=SimpleNamespace(allowed=True))
        rag = MagicMock()
        rag.retrieve = AsyncMock(return_value=result("unrelated", 0.2))
        rag.is_relevant.return_value = False
        rag.generate_answer = AsyncMock()
        handlers = BotHandlers(
            config=TelegramConfig(
                allowed_chat_ids=[-1001],
                bindings=[{"chat_id": -1001, "thread_id": 60, "kb_id": "default"}],
            ),
            bot_id=1,
            bot_username="test_bot",
            repository=repository,
            rag=rag,
            throttler=throttler,
            debouncer=MagicMock(),
            shadow_handler=MagicMock(),
            reply_sender=MagicMock(),
        )
        handlers._dispatch_fast_path_reply = AsyncMock()
        message = Message(
            message_id=20,
            date=datetime.now(UTC),
            chat=Chat(id=-1001, type=ChatType.SUPERGROUP),
            from_user=User(id=2, is_bot=False, first_name="User"),
            text="Хлоропласты?",
        )
        await handlers._handle_fast_path(
            message=message, chat_id=-1001, thread_id=60, user_id=2, raw_text=message.text
        )
        rag.generate_answer.assert_not_awaited()
        kwargs = handlers._dispatch_fast_path_reply.await_args.kwargs
        self.assertEqual(kwargs["cited_doc_ids"], [])
        self.assertEqual(kwargs["model_usage"], {})
        self.assertLess(len(kwargs["plain_reply_text"]), 150)


class PassiveCompoundQueueTests(unittest.IsolatedAsyncioTestCase):
    async def evaluate(self, confidence=0.9, score=0.6):
        from shared.contracts import PendingQuestion, TriageResult
        from tg_bot.debouncer import DebouncedBatch
        from tg_bot.watcher import PassiveWatcher

        now = datetime(2026, 12, 17, tzinfo=UTC)
        repository = MagicMock()
        repository.fetch_recent_messages = AsyncMock(return_value=[])
        repository.insert_audit_log = AsyncMock()
        repository.create_pending_question = AsyncMock(
            side_effect=lambda **kwargs: PendingQuestion(id=1, **kwargs)
        )
        rag = MagicMock()
        rag.retrieve = AsyncMock(return_value=result("both-objects-and-temperatures", score))
        llm = MagicMock()
        llm.generate_structured_with_usage = AsyncMock(
            return_value=LLMResult(
                value=TriageResult(
                    is_question=True,
                    needs_kb=True,
                    is_addressed_to_human_only=False,
                    confidence=confidence,
                    standalone_query=QUESTION,
                    reason="Есть сведения",
                ),
                usage=USAGE,
            )
        )
        watcher = PassiveWatcher(
            config=TelegramConfig(
                allowed_chat_ids=[-1001],
                bindings=[{"chat_id": -1001, "thread_id": 60, "kb_id": "default"}],
            ),
            retrieval_config=RetrievalConfig(),
            repository=repository,
            rag=rag,
            llm=llm,
            throttler=MagicMock(),
            shadow_handler=MagicMock(),
            reply_sender=MagicMock(),
            clock=lambda: now,
        )
        batch = DebouncedBatch(
            chat_id=-1001,
            thread_id=60,
            user_id=2,
            trigger_message_id=73,
            merged_message_ids=[73],
            text=QUESTION,
            first_at=now,
            last_at=now,
        )
        queued = await watcher.handle_debounced_batch(batch)
        return queued, repository, rag, llm, now

    async def test_relevant_compound_question_keeps_five_minute_wait(self):
        queued, repository, rag, _, now = await self.evaluate()
        self.assertEqual(queued.status.value, "waiting_human")
        self.assertEqual((queued.due_at - now).total_seconds(), 300)
        self.assertEqual(queued.thread_id, 60)
        repository.fetch_recent_messages.assert_awaited_once_with(
            chat_id=-1001, thread_id=60, limit=20, before_message_id=73
        )
        rag.retrieve.assert_awaited_once_with(QUESTION, recent_messages=[])

    async def test_confidence_threshold_not_lowered_for_compound_question(self):
        queued, repository, _, _, _ = await self.evaluate(confidence=0.69)
        self.assertIsNone(queued)
        repository.create_pending_question.assert_not_awaited()
        self.assertEqual(
            repository.insert_audit_log.await_args.args[0].event_type.value, "triage_skip"
        )

    async def test_irrelevant_question_does_not_call_triage(self):
        queued, _, _, llm, _ = await self.evaluate(score=0.2)
        self.assertIsNone(queued)
        llm.generate_structured_with_usage.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
