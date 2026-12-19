"""PostgreSQL repository for the syncer service (syncer_role privileges only).

Allowed tables per docs/contracts.md Section 3.3:
- `source_documents` (SELECT, INSERT, UPDATE)
- `index_jobs` (SELECT, INSERT, UPDATE via `shared.db.enqueue_job`)
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from shared.contracts import JobType, NormalizedDocument, SourceType
from shared.db import DatabasePool, enqueue_job
from shared.logging import get_logger

logger = get_logger(__name__)

UpsertAction = Literal["inserted", "updated", "revived", "unchanged"]


@dataclass(frozen=True, slots=True)
class UpsertResult:
    """Outcome of upserting a single NormalizedDocument into PostgreSQL."""

    doc_id: str
    action: UpsertAction
    sync_version: int
    job_id: int | None = None


class SyncerRepository:
    """Transactional persistence for source documents and index job enqueueing."""

    def __init__(self, pool: DatabasePool, *, kb_id: str = "default") -> None:
        self.kb_id = kb_id
        self._pool = pool.scoped(kb_id)

    def for_kb(self, kb_id: str) -> SyncerRepository:
        return SyncerRepository(self._pool, kb_id=kb_id)

    async def upsert_document(self, doc: NormalizedDocument) -> UpsertResult:
        """Atomically upsert a document and enqueue an UPSERT job only when changed.

        Runs within a single PostgreSQL transaction so `source_documents` and
        `index_jobs` never diverge. Unchanged active documents do not bump
        `sync_version` and do not enqueue a job.
        """
        if doc.kb_id != self.kb_id:
            raise ValueError("Document knowledge base does not match repository")
        async with self._pool.transaction() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    SELECT
                        sync_version,
                        content_hash,
                        title,
                        folder_path,
                        source_url,
                        doc_kind,
                        language,
                        mime_type,
                        is_deleted
                    FROM source_documents
                    WHERE doc_id = %s
                    FOR UPDATE
                    """,
                    (doc.doc_id,),
                )
                existing = await cur.fetchone()

                if existing is None:
                    await cur.execute(
                        """
                        INSERT INTO source_documents (
                            doc_id,
                            source_type,
                            external_id,
                            source_id,
                            title,
                            source_url,
                            mime_type,
                            doc_kind,
                            language,
                            folder_path,
                            content_hash,
                            raw_content,
                            source_modified_at,
                            sync_version,
                            indexed_version,
                            is_deleted,
                            metadata,
                            created_at,
                            updated_at
                        )
                        VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                            1, 0, FALSE, %s, NOW(), NOW()
                        )
                        """,
                        (
                            doc.doc_id,
                            doc.source_type.value,
                            doc.external_id,
                            doc.source_id,
                            doc.title,
                            doc.source_url,
                            doc.mime_type,
                            doc.doc_kind.value,
                            doc.language,
                            doc.folder_path,
                            doc.content_hash,
                            doc.raw_content,
                            doc.source_modified_at,
                            Jsonb(doc.metadata),
                        ),
                    )
                    inserted = True
                else:
                    inserted = False

            if inserted:
                job = await enqueue_job(
                    conn,
                    doc_id=doc.doc_id,
                    job_type=JobType.UPSERT,
                    target_version=1,
                )
                return UpsertResult(
                    doc_id=doc.doc_id,
                    action="inserted",
                    sync_version=1,
                    job_id=job.job_id,
                )

            assert existing is not None
            was_deleted = bool(existing["is_deleted"])
            changed = (
                was_deleted
                or existing["content_hash"] != doc.content_hash
                or existing["title"] != doc.title
                or existing["folder_path"] != doc.folder_path
                or existing["source_url"] != doc.source_url
                or existing["doc_kind"] != doc.doc_kind.value
                or existing["language"] != doc.language
                or existing["mime_type"] != doc.mime_type
            )

            current_version = int(existing["sync_version"])
            if not changed:
                return UpsertResult(
                    doc_id=doc.doc_id,
                    action="unchanged",
                    sync_version=current_version,
                    job_id=None,
                )

            new_version = current_version + 1
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE source_documents
                    SET title              = %s,
                        source_url         = %s,
                        mime_type          = %s,
                        doc_kind           = %s,
                        language           = %s,
                        folder_path        = %s,
                        content_hash       = %s,
                        raw_content        = %s,
                        source_modified_at = %s,
                        sync_version       = %s,
                        is_deleted         = FALSE,
                        metadata           = %s,
                        updated_at         = NOW()
                    WHERE doc_id = %s
                    """,
                    (
                        doc.title,
                        doc.source_url,
                        doc.mime_type,
                        doc.doc_kind.value,
                        doc.language,
                        doc.folder_path,
                        doc.content_hash,
                        doc.raw_content,
                        doc.source_modified_at,
                        new_version,
                        Jsonb(doc.metadata),
                        doc.doc_id,
                    ),
                )

            job = await enqueue_job(
                conn,
                doc_id=doc.doc_id,
                job_type=JobType.UPSERT,
                target_version=new_version,
            )
            action: UpsertAction = "revived" if was_deleted else "updated"
            return UpsertResult(
                doc_id=doc.doc_id,
                action=action,
                sync_version=new_version,
                job_id=job.job_id,
            )

    async def mark_deleted_missing(
        self,
        source_type: SourceType,
        seen_doc_ids: Collection[str],
        *,
        source_id: str = "default",
    ) -> list[str]:
        """Soft-delete active documents for `source_type` missing from `seen_doc_ids`.

        Sets `is_deleted = TRUE`, increments `sync_version`, and enqueues
        `JobType.DELETE` atomically within a single PostgreSQL transaction.
        """
        seen_set = set(seen_doc_ids)
        deleted_doc_ids: list[str] = []

        async with self._pool.transaction() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """
                    SELECT doc_id, sync_version
                    FROM source_documents
                    WHERE source_type = %s AND source_id = %s
                      AND is_deleted = FALSE
                    ORDER BY doc_id ASC
                    FOR UPDATE
                    """,
                    (source_type.value, source_id),
                )
                active_rows = await cur.fetchall()

            for row in active_rows:
                doc_id = str(row["doc_id"])
                if doc_id in seen_set:
                    continue

                new_version = int(row["sync_version"]) + 1
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE source_documents
                        SET is_deleted   = TRUE,
                            sync_version = %s,
                            updated_at   = NOW()
                        WHERE doc_id = %s
                        """,
                        (new_version, doc_id),
                    )
                await enqueue_job(
                    conn,
                    doc_id=doc_id,
                    job_type=JobType.DELETE,
                    target_version=new_version,
                )
                deleted_doc_ids.append(doc_id)

        if deleted_doc_ids:
            logger.info(
                "Marked missing source documents as deleted and enqueued DELETE jobs",
                extra={
                    "source_type": source_type.value,
                    "deleted_count": len(deleted_doc_ids),
                },
            )
        return deleted_doc_ids
