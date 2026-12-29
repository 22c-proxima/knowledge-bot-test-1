"""Real least-privilege/RLS + vector tests. Run with scripts/test_isolation.py only."""

from __future__ import annotations

import base64
import gzip
import json
import os
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from psycopg import errors
from qdrant_client import AsyncQdrantClient

from indexer.migrate_legacy import export_legacy_vectors, migrate_legacy_vectors
from indexer.repository import IndexerRepository
from indexer.worker import IndexerWorker
from shared.config import IndexerConfig, RetrievalConfig
from shared.contracts import (
    AuditEventType,
    ChunkPayload,
    DocKind,
    ModelEndpointConfig,
    NormalizedDocument,
    RoleModelConfig,
    SectionRecord,
    SourceType,
)
from shared.db import DatabasePool, require_knowledge_bases
from shared.qdrant_schema import build_chunk_point, ensure_collection, hybrid_search
from syncer.repository import SyncerRepository
from tg_bot.rag import RAGPipeline
from tg_bot.repository import AuditLogEntry, BotRepository


def role_config():
    return RoleModelConfig(
        embedding=ModelEndpointConfig(
            base_url="http://unused.invalid/v1", model="test-embed", dimensions=2
        ),
        triage=ModelEndpointConfig(base_url="http://unused.invalid/v1", model="test-triage"),
        answer=ModelEndpointConfig(base_url="http://unused.invalid/v1", model="test-answer"),
    )


def doc(kb, source="default"):
    return NormalizedDocument(
        kb_id=kb,
        source_id=source,
        source_type=SourceType.LOCAL_MD,
        external_id="same.md",
        title=kb,
        raw_content=f"Only {kb}",
        content_hash=f"hash-{kb}",
        doc_kind=DocKind.MARKDOWN,
    )


@unittest.skipUnless(
    os.environ.get("TEST_POSTGRES_HOST"), "Use scripts/test_isolation.py for disposable services"
)
class DatabaseIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pools = {}
        for role in ("syncer", "indexer", "bot"):
            pool = DatabasePool(
                f"postgresql://{role}_role:test-only@{os.environ['TEST_POSTGRES_HOST']}:5432/kb_test",
                max_size=2,
            )
            await pool.open()
            await require_knowledge_bases(pool, ["default", "serbia"])
            self.pools[role] = pool
        self.default = BotRepository(self.pools["bot"])
        self.serbia = BotRepository(self.pools["bot"], kb_id="serbia")

    async def asyncTearDown(self):
        for pool in self.pools.values():
            await pool.close()

    async def test_legacy_row_preserved_and_unscoped_access_denied(self):
        async with self.pools["bot"].connection() as conn:
            self.assertEqual(
                await (await conn.execute("SELECT * FROM source_documents")).fetchall(), []
            )
        async with self.pools["bot"].scoped("default").connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT * FROM source_documents WHERE doc_id='local_md:legacy.md'"
                )
            ).fetchone()
            self.assertEqual(row["kb_id"], "default")
            self.assertEqual(row["raw_content"], "Legacy content")
        with self.assertRaises((errors.NotNullViolation, errors.InsufficientPrivilege)):
            async with self.pools["bot"].connection() as conn:
                await conn.execute(
                    "INSERT INTO throttle_state(scope_key) VALUES ('missing-context')"
                )
        with self.assertRaises(errors.InsufficientPrivilege):
            async with self.pools["bot"].connection() as conn:
                await conn.execute(
                    "INSERT INTO throttle_state(kb_id,scope_key) "
                    "VALUES ('default','unscoped-explicit')"
                )
        with self.assertRaises(errors.InsufficientPrivilege):
            async with self.pools["bot"].scoped("serbia").transaction() as conn:
                await conn.execute(
                    "INSERT INTO throttle_state(kb_id,scope_key) "
                    "VALUES ('default','wrong-explicit')"
                )
        for kb in ("default", "serbia") * 5:
            async with self.pools["bot"].scoped(kb).connection() as conn:
                self.assertEqual(
                    (
                        await (
                            await conn.execute("SELECT current_setting('app.kb_id') AS kb")
                        ).fetchone()
                    )["kb"],
                    kb,
                )
        # Rollback must reset context too.
        with self.assertRaises(errors.DivisionByZero):
            async with self.pools["bot"].scoped("serbia").connection() as conn:
                await conn.execute("SELECT 1/0")
        async with self.pools["bot"].connection() as conn:
            self.assertEqual(
                await (await conn.execute("SELECT * FROM source_documents")).fetchall(), []
            )

    async def test_documents_queue_sections_and_composite_foreign_keys(self):
        docs = [doc("default"), doc("serbia"), doc("serbia", "second")]
        for document in docs:
            await SyncerRepository(self.pools["syncer"], kb_id=document.kb_id).upsert_document(
                document
            )
        for kb in ("default", "serbia"):
            repo = IndexerRepository(self.pools["indexer"], kb_id=kb)
            job = await repo.claim_next_job(worker_id=kb, lease_timeout_seconds=60)
            self.assertEqual(job.kb_id, kb)
            document = await repo.get_source_document(job.doc_id)
            self.assertEqual(document.kb_id, kb)
            section = SectionRecord(
                kb_id=kb,
                section_id=uuid4(),
                doc_id=document.doc_id,
                doc_version=1,
                section_order=0,
                content=f"Only {kb}",
                token_count=3,
            )
            await repo.replace_version_sections(
                doc_id=document.doc_id, doc_version=1, sections=[section]
            )
            await repo.commit_indexed_version(doc_id=document.doc_id, doc_version=1)
            other = self.serbia if kb == "default" else self.default
            self.assertEqual(await other.fetch_parent_sections([section.section_id]), [])
            await repo.complete_job(job_id=job.job_id)
        with self.assertRaises(errors.ForeignKeyViolation):
            async with self.pools["indexer"].scoped("serbia").transaction() as conn:
                await conn.execute(
                    "INSERT INTO doc_sections(doc_id,doc_version,section_order,"
                    "content,token_count) "
                    "VALUES (%s,1,99,'forged',1)",
                    (docs[0].doc_id,),
                )
        with self.assertRaises(errors.ForeignKeyViolation):
            async with self.pools["syncer"].scoped("serbia").transaction() as conn:
                await conn.execute(
                    "INSERT INTO index_jobs(doc_id,job_type,target_version) VALUES (%s,'upsert',1)",
                    (docs[0].doc_id,),
                )
        # Deletion of one source must not delete another source or KB.
        await SyncerRepository(self.pools["syncer"], kb_id="serbia").mark_deleted_missing(
            SourceType.LOCAL_MD, set(), source_id="second"
        )
        async with self.pools["bot"].scoped("serbia").connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT source_id,is_deleted FROM source_documents ORDER BY source_id"
                )
            ).fetchall()
            self.assertEqual(
                {r["source_id"]: r["is_deleted"] for r in rows}, {"default": False, "second": True}
            )

    async def test_history_pending_audit_throttle_and_privileges(self):
        chat, now = -99123, datetime.now(UTC)
        for i, repo in enumerate((self.default, self.serbia), start=1):
            await repo.save_chat_message(
                chat_id=chat,
                thread_id=7,
                message_id=i,
                user_id=8,
                username="test",
                is_bot=False,
                text=repo.kb_id,
            )
            pending = await repo.create_pending_question(
                chat_id=chat,
                thread_id=7,
                trigger_message_id=i,
                merged_message_ids=[i],
                user_id=8,
                question_text=repo.kb_id,
                due_at=now - timedelta(seconds=1),
            )
            self.assertEqual(pending.kb_id, repo.kb_id)
            await repo.insert_audit_log(
                AuditLogEntry(event_type=AuditEventType.TRIAGE_SKIP, question_text=repo.kb_id)
            )
            hit = await repo.record_throttle_hit(scope_key="same-global-key")
            self.assertEqual(hit.window_count, 1)
        for repo in (self.default, self.serbia):
            history = await repo.fetch_recent_messages(chat_id=chat, thread_id=7)
            self.assertEqual([r.text for r in history], [repo.kb_id])
            claimed = await repo.claim_due_waiting_questions()
            self.assertEqual([q.question.kb_id for q in claimed], [repo.kb_id])
            async with self.pools["bot"].scoped(repo.kb_id).connection() as conn:
                events = await (
                    await conn.execute("SELECT question_text FROM audit_log")
                ).fetchall()
                self.assertEqual([r["question_text"] for r in events], [repo.kb_id])
        with self.assertRaises(errors.InsufficientPrivilege):
            await self.serbia.save_chat_message(
                chat_id=chat,
                thread_id=7,
                message_id=1,
                user_id=8,
                username="test",
                is_bot=False,
                text="cannot steal",
            )
        for query in (
            "UPDATE knowledge_bases SET title='forbidden'",
            "DELETE FROM audit_log",
            "SELECT * FROM index_jobs",
        ):
            with self.assertRaises(errors.InsufficientPrivilege):
                async with self.pools["bot"].scoped("serbia").transaction() as conn:
                    await conn.execute(query)

    async def test_public_drive_sync_keeps_existing_data_when_listing_fails(self):
        from shared.contracts import GDriveSourceConfig
        from syncer.runner import SyncerRunner
        from syncer.sources.gdrive_public import (
            PublicDriveError,
            PublicGoogleDriveSource,
            PublicResponse,
        )

        public = PublicGoogleDriveSource(
            GDriveSourceConfig(
                auth_mode="public",
                kb_id="serbia",
                source_id="public_test",
                root_folder_ids=["root_A"],
                public_request_delay_seconds=0,
            )
        )
        public._inventory = AsyncMock(
            return_value=[
                (
                    {"id": "public_file_A", "name": "Article.md", "mimeType": "text/markdown"},
                    "Public",
                )
            ]
        )
        public._request_public = AsyncMock(
            return_value=PublicResponse(
                b"# Public article\nOnly public serbia", "application/octet-stream"
            )
        )
        runner = SyncerRunner(SyncerRepository(self.pools["syncer"]), [public])
        result = await runner.run_once()
        self.assertEqual(result.total_errors, 0)
        self.assertFalse(result.by_source_type["serbia/gdrive/public_test"].deletion_reconciled)
        public._inventory = AsyncMock(side_effect=PublicDriveError("Incomplete public listing"))
        self.assertEqual((await runner.run_once()).total_errors, 1)
        public._inventory = AsyncMock(return_value=[])
        self.assertEqual((await runner.run_once()).total_errors, 0)
        async with self.pools["bot"].scoped("serbia").connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT is_deleted,raw_content FROM source_documents "
                    "WHERE source_id='public_test'"
                )
            ).fetchone()
            self.assertFalse(row["is_deleted"])
            self.assertIn("Only public serbia", row["raw_content"])
        async with self.pools["bot"].scoped("default").connection() as conn:
            self.assertIsNone(
                await (
                    await conn.execute(
                        "SELECT doc_id FROM source_documents WHERE source_id='public_test'"
                    )
                ).fetchone()
            )

    async def test_mediawiki_attribution_is_pinned_until_index_commit(self):
        from shared.contracts import MediaWikiSourceConfig, SourceAttribution
        from syncer.sources.mediawiki import MediaWikiSource
        from tg_bot.formatter import format_sources_block
        from tg_bot.rag import build_citations

        source = MediaWikiSource(
            MediaWikiSourceConfig(
                kb_id="serbia",
                source_id="wiki_test",
                api_url="https://wiki.example/wiki/api.php",
                expected_license="CC-BY-SA-3.0",
                license_url="https://creativecommons.org/licenses/by-sa/3.0/",
            )
        )
        page = {"pageid": 123, "title": "Concept", "fullurl": "https://wiki.example/wiki/Concept"}

        def document(revid, text):
            return source._document(
                page, {"revid": revid, "timestamp": "2026-01-01T00:00:00Z", "content": text}, "ru"
            )

        doc1, doc2 = document(10, "First revision"), document(11, "Second revision")
        sync = SyncerRepository(self.pools["syncer"], kb_id="serbia")
        indexer = IndexerRepository(self.pools["indexer"], kb_id="serbia")
        await sync.upsert_document(doc1)
        first = SectionRecord(
            kb_id="serbia",
            section_id=uuid4(),
            doc_id=doc1.doc_id,
            doc_version=1,
            section_order=0,
            content=doc1.raw_content,
            token_count=3,
            attribution=SourceAttribution.model_validate(doc1.metadata["attribution"]),
        )
        await indexer.replace_version_sections(doc_id=doc1.doc_id, doc_version=1, sections=[first])
        await indexer.commit_indexed_version(doc_id=doc1.doc_id, doc_version=1)
        await sync.upsert_document(doc2)
        # Source metadata has revision 11, but visible text still belongs to revision 10.
        rows = await self.serbia.fetch_parent_sections([first.section_id])
        self.assertEqual(rows[0].content, "First revision")
        self.assertIn("oldid=10", rows[0].attribution.revision_url)
        second = first.model_copy(
            update={
                "section_id": uuid4(),
                "doc_version": 2,
                "content": doc2.raw_content,
                "attribution": SourceAttribution.model_validate(doc2.metadata["attribution"]),
            }
        )
        await indexer.replace_version_sections(doc_id=doc2.doc_id, doc_version=2, sections=[second])
        await indexer.commit_indexed_version(doc_id=doc2.doc_id, doc_version=2)
        self.assertEqual(await self.serbia.fetch_parent_sections([first.section_id]), [])
        rag = RAGPipeline(
            kb_id="serbia",
            qdrant=MagicMock(),
            collection_name="unused",
            llm=MagicMock(),
            repository=self.serbia,
            retrieval_config=RetrievalConfig(),
        )
        contexts = await rag.fetch_contexts_by_section_ids([second.section_id])
        html = format_sources_block(build_citations(contexts))
        self.assertIn("CC-BY-SA-3.0", html)
        self.assertIn("oldid=11", html)
        self.assertIn("авторы и история", html)
        self.assertEqual(await self.default.fetch_parent_sections([second.section_id]), [])


@unittest.skipUnless(os.environ.get("TEST_QDRANT_URL"), "Use scripts/test_isolation.py")
class VectorIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_scoped_dense_hybrid_and_idempotent_legacy_copy(self):
        client = AsyncQdrantClient(url=os.environ["TEST_QDRANT_URL"])
        role = role_config()
        try:
            legacy = await ensure_collection(client, role)
            payload = ChunkPayload(
                doc_id="local_md:legacy.md",
                doc_version=1,
                section_id=uuid4(),
                source_type=SourceType.LOCAL_MD,
                doc_kind=DocKind.MARKDOWN,
                title="Legacy",
                breadcrumb="Legacy",
                chunk_index=0,
                chunk_text="legacy solar",
            )
            point = build_chunk_point(payload, [1.0, 0.0])
            point.payload.pop("kb_id")
            point.payload.pop("source_id")
            await client.upsert(legacy, points=[point], wait=True)
            archive = await export_legacy_vectors(client, role)
            lines = gzip.decompress(base64.b64decode(archive["archive"])).splitlines()
            self.assertEqual(archive["points"], 1)
            self.assertEqual(json.loads(lines[1])["id"], point.id)
            for _ in range(2):
                result = await migrate_legacy_vectors(client, role, batch_size=1)
                self.assertEqual(result["points"], 1)
            self.assertEqual((await client.count(legacy, exact=True)).count, 1)
            default = role.qdrant_collection_name("default")
            foreign = payload.model_copy(
                update={"kb_id": "serbia", "doc_id": "forged", "section_id": uuid4()}
            )
            await client.upsert(default, points=[build_chunk_point(foreign, [0.0, 1.0])], wait=True)
            for query in ("legacy solar", "!"):
                result = await hybrid_search(
                    client, default, kb_id="default", query_text=query, dense_vector=[0.0, 1.0]
                )
                self.assertEqual(
                    [hit.payload.doc_id for hit in result.hits], ["local_md:legacy.md"]
                )
                self.assertAlmostEqual(result.top_dense_score, 0.0, places=5)
            serbia = await ensure_collection(client, role, kb_id="serbia")
            empty = await hybrid_search(
                client, serbia, kb_id="serbia", query_text="legacy solar", dense_vector=[1.0, 0.0]
            )
            self.assertEqual(empty.hits, [])
        finally:
            await client.close()

    async def test_worker_and_rag_end_to_end_cannot_expand_a_forged_foreign_parent(self):
        pools = {}
        client = AsyncQdrantClient(url=os.environ["TEST_QDRANT_URL"])
        role = role_config()
        role = role.model_copy(
            update={"embedding": role.embedding.model_copy(update={"model": "e2e-embed"})}
        )
        llm = MagicMock()

        async def embeddings(texts, **kwargs):
            return [[1.0, 0.0] for _ in texts]

        llm.embed_texts = AsyncMock(side_effect=embeddings)
        try:
            for name in ("syncer", "indexer", "bot"):
                pools[name] = DatabasePool(
                    f"postgresql://{name}_role:test-only@{os.environ['TEST_POSTGRES_HOST']}:5432/kb_test"
                )
                await pools[name].open()
            contexts = {}
            for kb in ("default", "serbia"):
                document = doc(kb).model_copy(update={"external_id": "e2e.md"})
                await SyncerRepository(pools["syncer"], kb_id=kb).upsert_document(document)
                worker = IndexerWorker(
                    kb_id=kb,
                    repository=IndexerRepository(pools["indexer"], kb_id=kb),
                    qdrant=client,
                    llm=llm,
                    role_config=role,
                    indexer_config=IndexerConfig(summarize_code_files=False),
                )
                stats = await worker.run_once()
                self.assertEqual(stats.failed, 0)
                rag = RAGPipeline(
                    kb_id=kb,
                    qdrant=client,
                    collection_name=role.qdrant_collection_name(kb),
                    llm=llm,
                    repository=BotRepository(pools["bot"], kb_id=kb),
                    retrieval_config=RetrievalConfig(),
                )
                result = await rag.retrieve("Only")
                self.assertTrue(result.contexts)
                self.assertTrue(all(ctx.kb_id == kb for ctx in result.contexts))
                self.assertTrue(any(ctx.doc_id == document.doc_id for ctx in result.contexts))
                contexts[kb] = result.contexts
            foreign_parent = contexts["serbia"][0]
            forged = ChunkPayload(
                kb_id="default",
                doc_id=foreign_parent.doc_id,
                doc_version=1,
                section_id=foreign_parent.section_id,
                source_type=SourceType.LOCAL_MD,
                doc_kind=DocKind.MARKDOWN,
                title="Forged",
                breadcrumb="Forged",
                chunk_index=0,
                chunk_text="Only serbia",
            )
            await client.upsert(
                role.qdrant_collection_name("default"),
                points=[build_chunk_point(forged, [1.0, 0.0])],
                wait=True,
            )
            rag = RAGPipeline(
                kb_id="default",
                qdrant=client,
                collection_name=role.qdrant_collection_name("default"),
                llm=llm,
                repository=BotRepository(pools["bot"]),
                retrieval_config=RetrievalConfig(),
            )
            result = await rag.retrieve("Only serbia")
            self.assertTrue(result.contexts)
            self.assertTrue(
                all(
                    ctx.kb_id == "default" and "serbia" not in ctx.content
                    for ctx in result.contexts
                )
            )
            self.assertEqual(
                await rag.fetch_contexts_by_section_ids([foreign_parent.section_id]), []
            )
            llm.generate_text_with_usage.assert_not_called()
        finally:
            for pool in pools.values():
                await pool.close()
            await client.close()

    async def test_adopt_existing_scoped_model_index_without_legacy_copy(self):
        client = AsyncQdrantClient(url=os.environ["TEST_QDRANT_URL"])
        role = role_config()
        role = role.model_copy(
            update={"embedding": role.embedding.model_copy(update={"model": "scoped-only"})}
        )
        try:
            collection = await ensure_collection(client, role, kb_id="default")
            payload = ChunkPayload(
                kb_id="default",
                source_id="default",
                doc_id="local_md:scoped.md",
                doc_version=1,
                section_id=uuid4(),
                source_type=SourceType.LOCAL_MD,
                doc_kind=DocKind.MARKDOWN,
                title="Scoped",
                breadcrumb="Scoped",
                chunk_index=0,
                chunk_text="Existing",
            )
            point = build_chunk_point(payload, [1.0, 0.0])
            await client.upsert(collection, points=[point], wait=True)
            result = await migrate_legacy_vectors(client, role)
            self.assertTrue(result["existing_scoped_index"])
            self.assertEqual(result["points"], 1)
            point.payload["kb_id"] = "serbia"
            await client.upsert(collection, points=[point], wait=True)
            with self.assertRaises(RuntimeError):
                await migrate_legacy_vectors(client, role)
        finally:
            await client.close()
