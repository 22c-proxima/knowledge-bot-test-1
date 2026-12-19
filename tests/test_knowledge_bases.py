"""No-network tests of fail-closed routing, scoped identity, retrieval and migration."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from aiogram.types import Chat, Message, User
from pydantic import ValidationError

from shared.config import (
    AppConfig,
    KnowledgeBaseConfig,
    RetrievalConfig,
    TelegramConfig,
    load_app_config,
)
from shared.contracts import (
    ChunkPayload,
    DocKind,
    HybridSearchResult,
    NormalizedDocument,
    SearchHit,
    SourceType,
)
from shared.qdrant_schema import hybrid_search
from tg_bot.rag import RAGPipeline
from tg_bot.repository import ParentSectionRecord
from tg_bot.routing import KnowledgeBaseRouter
from tg_bot.watcher import PassiveWatcher

ROOT = Path(__file__).resolve().parents[1]


def config():
    return TelegramConfig(
        allowed_chat_ids=[-1001],
        bindings=[
            {"chat_id": -1001, "thread_id": 60, "kb_id": "default"},
            {"chat_id": -1001, "thread_id": 70, "kb_id": "serbia"},
        ],
    )


def document(kb_id="default", source_id="default", external_id="same.md"):
    return NormalizedDocument(
        kb_id=kb_id,
        source_id=source_id,
        source_type=SourceType.LOCAL_MD,
        external_id=external_id,
        title="Test",
        raw_content="Content",
        content_hash="hash",
        doc_kind=DocKind.MARKDOWN,
    )


def payload(kb_id="default"):
    return ChunkPayload(
        kb_id=kb_id,
        doc_id="test",
        doc_version=1,
        section_id=uuid4(),
        source_type=SourceType.LOCAL_MD,
        doc_kind=DocKind.MARKDOWN,
        title="Test",
        breadcrumb="Test",
        chunk_index=0,
        chunk_text="Test",
    )


class ConfigurationTests(unittest.TestCase):
    def test_explicit_fallback_and_topic_override(self):
        cfg = TelegramConfig(
            allowed_chat_ids=[-1],
            bindings=[
                {"chat_id": -1, "kb_id": "default"},
                {"chat_id": -1, "thread_id": 7, "kb_id": "serbia"},
            ],
        )
        self.assertEqual(cfg.resolve_kb(-1, 0), "default")
        self.assertEqual(cfg.resolve_kb(-1, 7), "serbia")
        self.assertIsNone(cfg.resolve_kb(-2, 7))
        self.assertIsNone(config().resolve_kb(-1001, 99))
        self.assertIsNone(TelegramConfig(allowed_chat_ids=[-1]).resolve_kb(-1, 0))

    def test_identity_preserves_legacy_but_separates_kb_and_source(self):
        docs = [document(), document("serbia"), document(source_id="other")]
        self.assertEqual(docs[0].doc_id, "local_md:same.md")
        self.assertEqual(len({doc.doc_id for doc in docs}), 3)

    def test_configuration_rejects_ambiguous_and_unknown_references(self):
        raw = load_app_config(ROOT / "config.example.yaml").model_dump()
        for override in [
            {"knowledge_bases": [{"id": "default", "title": "A"}] * 2},
            {
                "telegram": {
                    "allowed_chat_ids": [-1],
                    "bindings": [{"chat_id": -1, "kb_id": "unknown"}],
                }
            },
            {"telegram": {"bindings": [{"chat_id": -1, "kb_id": "default"}]}},
            {
                "telegram": {
                    "allowed_chat_ids": [-1],
                    "bindings": [{"chat_id": -1, "kb_id": "default"}] * 2,
                }
            },
            {
                "sources": {
                    "enabled": [
                        {"type": "local_md", "root_dir": "/a"},
                        {"type": "local_md", "root_dir": "/b"},
                    ]
                }
            },
            {"sources": {"enabled": [{"type": "local_md", "root_dir": "/a", "kb_id": "unknown"}]}},
        ]:
            with self.subTest(override=override), self.assertRaises(ValidationError):
                AppConfig.model_validate(raw | override)
        for bad in ("../default", "UPPER", "a" * 49, "x:y"):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                KnowledgeBaseConfig(id=bad, title="Invalid")

    def test_collection_names_are_scoped_and_legacy_name_is_retained(self):
        role = load_app_config(ROOT / "config.example.yaml").llm
        self.assertNotEqual(role.qdrant_collection_name(), role.qdrant_collection_name("default"))
        self.assertNotEqual(
            role.qdrant_collection_name("default"), role.qdrant_collection_name("serbia")
        )


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.handlers = {
            kb: SimpleNamespace(handle_message=AsyncMock(), handle_edited_message=AsyncMock())
            for kb in ("default", "serbia")
        }
        self.sender = SimpleNamespace(send_reply=AsyncMock())
        self.router = KnowledgeBaseRouter(
            config=config(),
            knowledge_bases=[
                KnowledgeBaseConfig(id="default", title="Solar"),
                KnowledgeBaseConfig(id="serbia", title="Serbia"),
            ],
            handlers=self.handlers,
            reply_sender=self.sender,
            bot_id=1,
            bot_username="test_bot",
        )

    def message(self, thread=60, text="Hello", chat=-1001):
        return Message(
            message_id=50,
            date=datetime.now(UTC),
            message_thread_id=thread,
            chat=Chat(id=chat, type="supergroup"),
            from_user=User(id=2, is_bot=False, first_name="Test"),
            text=text,
        )

    async def test_routes_new_and_edited_messages_to_exactly_one_kb(self):
        for thread, kb in [(60, "default"), (70, "serbia")]:
            await self.router.handle_message(self.message(thread))
            await self.router.handle_edited_message(self.message(thread))
            self.assertEqual(self.handlers[kb].handle_message.await_count, 1)
            self.assertEqual(self.handlers[kb].handle_edited_message.await_count, 1)

    async def test_unbound_messages_never_reach_handlers(self):
        await self.router.handle_message(self.message(99))
        self.sender.send_reply.assert_not_awaited()
        await self.router.handle_message(self.message(99, "@test_bot question"))
        self.sender.send_reply.assert_awaited_once()
        for handler in self.handlers.values():
            handler.handle_message.assert_not_awaited()

    async def test_kb_info_works_bound_and_unbound_without_rag(self):
        await self.router.handle_message(self.message(70, "/kb@test_bot"))
        self.assertIn("serbia", self.sender.send_reply.await_args.kwargs["html_chunks"][0])
        await self.router.handle_message(self.message(99, "/kb"))
        self.assertIn("не назначена", self.sender.send_reply.await_args.kwargs["html_chunks"][0])
        for handler in self.handlers.values():
            handler.handle_message.assert_not_awaited()

    async def test_forbidden_chat_gets_no_notice(self):
        await self.router.handle_message(self.message(60, "/kb", chat=-999))
        self.sender.send_reply.assert_not_awaited()


class RetrievalIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_filters_both_prefetches_dense_gate_and_fusion(self):
        client = MagicMock()
        client.query_batch_points = AsyncMock(return_value=[SimpleNamespace(points=[])] * 2)
        await hybrid_search(
            client, "scoped", query_text="test question", dense_vector=[1.0, 0.0], kb_id="serbia"
        )
        requests = client.query_batch_points.await_args.kwargs["requests"]
        for filt in [
            requests[0].filter,
            *(p.filter for p in requests[0].prefetch),
            requests[1].filter,
        ]:
            self.assertEqual(filt.must[0].key, "kb_id")
            self.assertEqual(filt.must[0].match.value, "serbia")
        client.query_points = AsyncMock(return_value=SimpleNamespace(points=[]))
        await hybrid_search(
            client, "scoped", query_text="!", dense_vector=[1.0, 0.0], kb_id="serbia"
        )
        self.assertEqual(
            client.query_points.await_args.kwargs["query_filter"].must[0].match.value, "serbia"
        )

    async def test_rejects_foreign_vector_and_parent_context(self):
        repo = SimpleNamespace(fetch_parent_sections=AsyncMock(return_value=[]))
        llm = SimpleNamespace(embed_texts=AsyncMock(return_value=[[1.0, 0.0]]))
        rag = RAGPipeline(
            qdrant=MagicMock(),
            collection_name="scoped",
            llm=llm,
            repository=repo,
            retrieval_config=RetrievalConfig(),
            kb_id="serbia",
        )
        foreign = payload("default")
        rag._run_hybrid_search = AsyncMock(
            return_value=HybridSearchResult(
                hits=[SearchHit(point_id=str(uuid4()), score=0.9, payload=foreign)],
                top_dense_score=0.9,
            )
        )
        result = await rag.retrieve("test")
        self.assertFalse(result.contexts)
        self.assertFalse(rag.is_relevant(result))
        self.assertEqual(repo.fetch_parent_sections.await_args.args[0], [])
        parent = ParentSectionRecord(
            kb_id="default",
            section_id=foreign.section_id,
            doc_id="test",
            doc_version=1,
            section_order=0,
            content="secret",
            token_count=1,
            title="Secret",
            doc_kind=DocKind.MARKDOWN,
        )
        repo.fetch_parent_sections.return_value = [parent]
        self.assertEqual(await rag.fetch_contexts_by_section_ids([foreign.section_id]), [])

    async def test_changed_binding_prevents_delayed_answer_before_model_calls(self):
        repo = SimpleNamespace(mark_pending_question_status=AsyncMock())
        llm, rag = MagicMock(), MagicMock()
        watcher = PassiveWatcher(
            kb_id="default",
            config=config(),
            retrieval_config=RetrievalConfig(),
            repository=repo,
            llm=llm,
            rag=rag,
            throttler=MagicMock(),
            shadow_handler=MagicMock(),
            reply_sender=MagicMock(),
        )
        pending = SimpleNamespace(id=1, kb_id="default", chat_id=-1001, thread_id=70)
        await watcher._process_due_question(pending, datetime.now(UTC))
        self.assertEqual(
            repo.mark_pending_question_status.await_args.kwargs["triage_reason"],
            "kb_binding_changed",
        )
        self.assertFalse(llm.mock_calls)
        self.assertFalse(rag.mock_calls)


class SyncScopeTests(unittest.IsolatedAsyncioTestCase):
    async def test_reconciliation_uses_kb_type_and_source_and_skips_failed_listings(self):
        from syncer.runner import SyncerRunner

        def source(kb, sid, fail=False):
            async def listing():
                if fail:
                    raise RuntimeError("test listing failed")
                yield document(kb, sid)

            return SimpleNamespace(
                kb_id=kb, source_id=sid, source_type=SourceType.LOCAL_MD, list_documents=listing
            )

        repos = {
            kb: SimpleNamespace(
                upsert_document=AsyncMock(return_value=SimpleNamespace(action="unchanged")),
                mark_deleted_missing=AsyncMock(return_value=[]),
            )
            for kb in ("default", "serbia")
        }
        root = SimpleNamespace(for_kb=lambda kb: repos[kb])
        runner = SyncerRunner(
            repository=root,
            sources=[
                source("default", "default"),
                source("serbia", "articles"),
                source("serbia", "broken", True),
            ],
            poll_interval_seconds=60,
        )
        summary = await runner.run_once()
        self.assertEqual(summary.total_errors, 1)
        repos["default"].mark_deleted_missing.assert_awaited_once_with(
            SourceType.LOCAL_MD, {document().doc_id}, source_id="default"
        )
        repos["serbia"].mark_deleted_missing.assert_awaited_once_with(
            SourceType.LOCAL_MD, {document("serbia", "articles").doc_id}, source_id="articles"
        )

    async def test_foreign_source_document_is_not_upserted_or_reconciled(self):
        from syncer.runner import SyncerRunner

        async def listing():
            yield document("default")

        source = SimpleNamespace(
            kb_id="serbia",
            source_id="default",
            source_type=SourceType.LOCAL_MD,
            list_documents=listing,
        )
        repo = SimpleNamespace(upsert_document=AsyncMock(), mark_deleted_missing=AsyncMock())
        root = SimpleNamespace(for_kb=lambda kb: repo)
        summary = await SyncerRunner(
            repository=root, sources=[source], poll_interval_seconds=60
        ).run_once()
        self.assertEqual(summary.total_errors, 1)
        repo.upsert_document.assert_not_awaited()
        repo.mark_deleted_missing.assert_not_awaited()
