"""Async indexer worker implementing ADR-002 atomic versioned indexing."""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient, models

from indexer.chunker import chunk_document
from indexer.cleaner import clean_document
from indexer.repository import IndexerRepository, SourceDocumentRecord
from indexer.summarizer import CodeSummarizer
from shared.config import IndexerConfig
from shared.contracts import DocKind, IndexJob, JobType, RoleModelConfig, SourceAttribution
from shared.llm import LLMClient
from shared.logging import get_logger
from shared.qdrant_schema import (
    build_chunk_point,
    delete_doc_points,
    delete_old_doc_versions,
    ensure_collection,
    upsert_chunk_points,
)

logger = get_logger(__name__)


@dataclass(slots=True)
class WorkerStats:
    """Counters for jobs processed during a worker run."""

    processed: int = 0
    succeeded: int = 0
    skipped: int = 0
    failed: int = 0


async def _wait_or_stop(stop_event: asyncio.Event, timeout: float) -> bool:
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=timeout)
        return True
    except TimeoutError:
        return False


class IndexerWorker:
    """Queue consumer executing atomic versioned Parent-Child indexing into Postgres + Qdrant."""

    def __init__(
        self,
        *,
        repository: IndexerRepository,
        qdrant: AsyncQdrantClient,
        llm: LLMClient,
        role_config: RoleModelConfig,
        indexer_config: IndexerConfig,
        summarizer: CodeSummarizer | None = None,
        embed_batch_size: int = 64,
        qdrant_batch_size: int = 64,
        worker_prefix: str | None = None,
        kb_id: str = "default",
    ) -> None:
        self.kb_id = kb_id
        self._repository = repository
        self._qdrant = qdrant
        self._llm = llm
        self._role_config = role_config
        self._config = indexer_config
        self._summarizer = (
            summarizer if summarizer is not None else CodeSummarizer(llm, config=indexer_config)
        )
        self._embed_batch_size = embed_batch_size
        self._qdrant_batch_size = qdrant_batch_size
        self._worker_prefix = worker_prefix or f"{socket.gethostname()}:{os.getpid()}"
        self._collection_name: str | None = None

    @property
    def collection_name(self) -> str:
        if self._collection_name is None:
            return self._role_config.qdrant_collection_name(self.kb_id)
        return self._collection_name

    async def initialize(self) -> str:
        """Ensure the embedding-bound Qdrant hybrid collection and payload indexes exist."""
        self._collection_name = await ensure_collection(
            self._qdrant, self._role_config, kb_id=self.kb_id
        )
        logger.info(
            "Indexer Qdrant collection ready",
            extra={"collection_name": self._collection_name},
        )
        return self._collection_name

    @contextlib.asynccontextmanager
    async def _lease_heartbeat(
        self,
        *,
        job_id: int,
        worker_id: str,
    ) -> AsyncIterator[None]:
        """Keep `index_jobs.locked_at` fresh while indexing large multi-page documents."""
        interval = max(5.0, min(60.0, self._config.lease_timeout_seconds / 3.0))
        stop_hb = asyncio.Event()

        async def _beat() -> None:
            while not await _wait_or_stop(stop_hb, interval):
                try:
                    ok = await self._repository.heartbeat_job(
                        job_id=job_id,
                        worker_id=worker_id,
                    )
                    if not ok:
                        logger.warning(
                            "Job lease heartbeat returned no matching row",
                            extra={"job_id": job_id, "worker_id": worker_id},
                        )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Failed to refresh job lease heartbeat",
                        extra={"job_id": job_id, "worker_id": worker_id},
                        exc_info=True,
                    )

        task = asyncio.create_task(_beat(), name=f"heartbeat-{job_id}")
        try:
            yield
        finally:
            stop_hb.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def process_job(self, job: IndexJob, *, worker_id: str) -> str:
        """Execute a single claimed `IndexJob` with lease heartbeat and retry/backoff on error.

        Returns one of `"succeeded"`, `"skipped"`, or `"failed"`.
        """
        if job.kb_id != self.kb_id:
            raise ValueError("Indexer received a foreign knowledge base job")
        started = time.monotonic()
        collection = self.collection_name

        try:
            async with self._lease_heartbeat(job_id=job.job_id, worker_id=worker_id):
                doc = await self._repository.get_source_document(job.doc_id)

                if doc is None:
                    await self._execute_delete_missing(
                        doc_id=job.doc_id,
                        collection=collection,
                        job_id=job.job_id,
                    )
                    return "succeeded"

                if doc.kb_id != self.kb_id:
                    raise ValueError("Indexer received a foreign knowledge base document")

                if doc.is_deleted:
                    target_version = doc.sync_version
                    await self._execute_delete(
                        doc_id=doc.doc_id,
                        target_version=target_version,
                        collection=collection,
                        job_id=job.job_id,
                    )
                    duration_ms = int((time.monotonic() - started) * 1000)
                    logger.info(
                        "Completed DELETE indexing job",
                        extra={
                            "job_id": job.job_id,
                            "doc_id": doc.doc_id,
                            "target_version": target_version,
                            "duration_ms": duration_ms,
                        },
                    )
                    return "succeeded"

                if job.job_type == JobType.DELETE:
                    logger.info(
                        "DELETE job superseded by revived document; reconciling live state",
                        extra={
                            "job_id": job.job_id,
                            "doc_id": doc.doc_id,
                            "job_target_version": job.target_version,
                            "sync_version": doc.sync_version,
                            "indexed_version": doc.indexed_version,
                        },
                    )

                if doc.indexed_version >= doc.sync_version:
                    await self._repository.complete_job(job_id=job.job_id)
                    logger.info(
                        "Skipping already up-to-date document",
                        extra={
                            "job_id": job.job_id,
                            "doc_id": doc.doc_id,
                            "sync_version": doc.sync_version,
                            "indexed_version": doc.indexed_version,
                        },
                    )
                    return "skipped"

                sections_count, chunks_count, has_summary = await self._execute_upsert(
                    doc=doc,
                    collection=collection,
                    job_id=job.job_id,
                )
                duration_ms = int((time.monotonic() - started) * 1000)
                logger.info(
                    "Completed UPSERT indexing job",
                    extra={
                        "job_id": job.job_id,
                        "doc_id": doc.doc_id,
                        "doc_version": doc.sync_version,
                        "doc_kind": doc.doc_kind.value,
                        "sections_count": sections_count,
                        "chunks_count": chunks_count,
                        "has_code_summary": has_summary,
                        "duration_ms": duration_ms,
                    },
                )
                return "succeeded"
        except asyncio.CancelledError:
            logger.warning(
                "Indexing job cancelled during shutdown; lease will be reclaimed",
                extra={"job_id": job.job_id, "doc_id": job.doc_id, "worker_id": worker_id},
            )
            raise
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            logger.exception(
                "Indexing job failed",
                extra={
                    "job_id": job.job_id,
                    "doc_id": job.doc_id,
                    "job_type": job.job_type.value,
                    "attempts": job.attempts,
                    "max_attempts": job.max_attempts,
                },
            )
            new_status = await self._repository.fail_job(job_id=job.job_id, error=error_msg)
            logger.info(
                "Recorded failed indexing job state",
                extra={
                    "job_id": job.job_id,
                    "doc_id": job.doc_id,
                    "next_status": new_status.value if new_status is not None else "discarded",
                },
            )
            return "failed"

    async def _execute_upsert(
        self,
        *,
        doc: SourceDocumentRecord,
        collection: str,
        job_id: int,
    ) -> tuple[int, int, bool]:
        """Strict ADR-002 atomic versioned upsert sequence."""
        version = doc.sync_version

        # 1. Clean raw content (strip base64 images & normalize whitespace for Markdown)
        cleaned = clean_document(
            doc.raw_content,
            doc_kind=doc.doc_kind,
            strip_base64_images=self._config.strip_base64_images,
        )

        # 2. Optional semantic summary for code files via TRIAGE_MODEL (graceful fallback)
        code_summary: str | None = None
        if doc.doc_kind == DocKind.CODE and self._config.summarize_code_files and cleaned.strip():
            code_summary = await self._summarizer.summarize_code(
                title=doc.title,
                language=doc.language,
                folder_path=doc.folder_path,
                code=cleaned,
                doc_id=doc.doc_id,
            )

        # 3. Structure-aware Parent-Child chunking
        chunk_result = chunk_document(
            doc_id=doc.doc_id,
            doc_version=version,
            source_type=doc.source_type,
            doc_kind=doc.doc_kind,
            title=doc.title,
            folder_path=doc.folder_path,
            source_url=doc.source_url,
            source_modified_at=doc.source_modified_at,
            language=doc.language,
            cleaned_content=cleaned,
            chunking_config=self._config.chunking,
            code_summary=code_summary,
        )

        attribution = (
            SourceAttribution.model_validate(doc.metadata["attribution"])
            if doc.metadata.get("attribution")
            else None
        )
        section_updates = {"kb_id": self.kb_id, "attribution": attribution}
        if attribution:
            section_updates["section_url"] = attribution.revision_url
        sections = [sec.model_copy(update=section_updates) for sec in chunk_result.sections]
        chunks = [
            chunk.model_copy(
                update={
                    "kb_id": self.kb_id,
                    "source_id": doc.source_id,
                    **({"section_url": attribution.revision_url} if attribution else {}),
                }
            )
            for chunk in chunk_result.chunks
        ]

        # 4. Embed child chunks in batches & construct hybrid dense+sparse points
        points: list[models.PointStruct] = []
        if chunks:
            chunk_texts = [chunk.chunk_text for chunk in chunks]
            dense_vectors = await self._llm.embed_texts(
                chunk_texts,
                batch_size=self._embed_batch_size,
            )
            points = [
                build_chunk_point(payload, vector)
                for payload, vector in zip(chunks, dense_vectors, strict=True)
            ]

        # 5. Stage new Parent sections for (doc_id, version)
        await self._repository.replace_version_sections(
            doc_id=doc.doc_id,
            doc_version=version,
            sections=sections,
        )

        # 6. Upsert new Qdrant points BEFORE deleting old version (wait=True enforced)
        if points:
            await upsert_chunk_points(
                self._qdrant,
                collection,
                points,
                batch_size=self._qdrant_batch_size,
            )

        # 7. ATOMIC COMMIT POINT: advance source_documents.indexed_version = version
        await self._repository.commit_indexed_version(
            doc_id=doc.doc_id,
            doc_version=version,
        )

        # 8. Cleanup old versions strictly AFTER commit point
        await delete_old_doc_versions(
            self._qdrant,
            collection,
            doc_id=doc.doc_id,
            keep_version=version,
        )
        await self._repository.delete_old_sections(
            doc_id=doc.doc_id,
            keep_version=version,
        )

        # 9. Mark queue job done
        await self._repository.complete_job(job_id=job_id)

        return (len(chunk_result.sections), len(chunk_result.chunks), code_summary is not None)

    async def _execute_delete(
        self,
        *,
        doc_id: str,
        target_version: int,
        collection: str,
        job_id: int,
    ) -> None:
        """Delete Sequence per docs/contracts.md Section 4.4."""
        await delete_doc_points(self._qdrant, collection, doc_id=doc_id)
        await self._repository.delete_all_sections(doc_id=doc_id)
        await self._repository.commit_deleted_version(doc_id=doc_id, doc_version=target_version)
        await self._repository.complete_job(job_id=job_id)

    async def _execute_delete_missing(
        self,
        *,
        doc_id: str,
        collection: str,
        job_id: int,
    ) -> None:
        """Cleanup vectors and sections if `source_documents` row no longer exists."""
        await delete_doc_points(self._qdrant, collection, doc_id=doc_id)
        await self._repository.delete_all_sections(doc_id=doc_id)
        await self._repository.complete_job(job_id=job_id)

    async def _worker_loop(
        self,
        *,
        worker_index: int,
        stop_event: asyncio.Event,
        once: bool,
        stats: WorkerStats,
    ) -> None:
        worker_id = f"{self._worker_prefix}:w{worker_index}"
        while not stop_event.is_set():
            job = await self._repository.claim_next_job(
                worker_id=worker_id,
                lease_timeout_seconds=self._config.lease_timeout_seconds,
            )
            if job is None:
                if once:
                    return
                if await _wait_or_stop(stop_event, self._config.poll_interval_seconds):
                    return
                continue

            outcome = await self.process_job(job, worker_id=worker_id)
            stats.processed += 1
            if outcome == "succeeded":
                stats.succeeded += 1
            elif outcome == "skipped":
                stats.skipped += 1
            else:
                stats.failed += 1

    async def run_once(self, stop_event: asyncio.Event | None = None) -> WorkerStats:
        """Ensure collection and drain all currently claimable due jobs, then exit."""
        await self.initialize()
        event = stop_event if stop_event is not None else asyncio.Event()
        stats = WorkerStats()
        concurrency = self._config.worker_concurrency

        async with asyncio.TaskGroup() as tg:
            for idx in range(concurrency):
                tg.create_task(
                    self._worker_loop(
                        worker_index=idx,
                        stop_event=event,
                        once=True,
                        stats=stats,
                    ),
                    name=f"indexer-once-{idx}",
                )

        logger.info(
            "Indexer one-shot drain completed",
            extra={
                "processed": stats.processed,
                "succeeded": stats.succeeded,
                "skipped": stats.skipped,
                "failed": stats.failed,
            },
        )
        return stats

    async def run_forever(self, stop_event: asyncio.Event) -> WorkerStats:
        """Ensure collection and run concurrent worker loops until `stop_event` is set."""
        await self.initialize()
        stats = WorkerStats()
        concurrency = self._config.worker_concurrency

        logger.info(
            "Starting indexer worker pool",
            extra={
                "concurrency": concurrency,
                "poll_interval_seconds": self._config.poll_interval_seconds,
                "lease_timeout_seconds": self._config.lease_timeout_seconds,
                "collection_name": self.collection_name,
            },
        )

        async with asyncio.TaskGroup() as tg:
            for idx in range(concurrency):
                tg.create_task(
                    self._worker_loop(
                        worker_index=idx,
                        stop_event=stop_event,
                        once=False,
                        stats=stats,
                    ),
                    name=f"indexer-worker-{idx}",
                )

        logger.info(
            "Indexer worker pool stopped gracefully",
            extra={
                "processed": stats.processed,
                "succeeded": stats.succeeded,
                "skipped": stats.skipped,
                "failed": stats.failed,
            },
        )
        return stats
