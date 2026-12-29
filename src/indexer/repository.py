"""PostgreSQL repository for the indexer service (indexer_role privileges only).

Allowed operations per docs/contracts.md Section 3.3:
- `source_documents`: SELECT + column-restricted `UPDATE (indexed_version, updated_at)` ONLY
- `doc_sections`: SELECT, INSERT, UPDATE, DELETE
- `index_jobs`: SELECT, UPDATE, DELETE (via `shared.db` queue helpers)
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from shared.contracts import DocKind, IndexJob, JobStatus, SectionRecord, SourceType
from shared.db import (
    DatabasePool,
    claim_next_job,
    complete_job,
    fail_job,
    heartbeat_job,
)


class SourceDocumentRecord(BaseModel):
    """Read-only projection of a `source_documents` row consumed by the indexer."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = "default"
    source_id: str = "default"
    doc_id: str
    source_type: SourceType
    external_id: str
    title: str
    source_url: str | None = None
    mime_type: str = "text/markdown"
    doc_kind: DocKind
    language: str | None = None
    folder_path: str = ""
    content_hash: str
    raw_content: str
    source_modified_at: datetime | None = None
    sync_version: int
    indexed_version: int
    is_deleted: bool
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime


class IndexerRepository:
    """Least-privilege PostgreSQL data access layer for `indexer_role`."""

    def __init__(self, pool: DatabasePool, *, kb_id: str = "default") -> None:
        self.kb_id = kb_id
        self._pool = pool.scoped(kb_id)

    async def claim_next_job(
        self,
        *,
        worker_id: str,
        lease_timeout_seconds: int,
    ) -> IndexJob | None:
        return await claim_next_job(
            self._pool,
            worker_id=worker_id,
            lease_timeout_seconds=lease_timeout_seconds,
        )

    async def heartbeat_job(self, *, job_id: int, worker_id: str) -> bool:
        return await heartbeat_job(self._pool, job_id=job_id, worker_id=worker_id)

    async def complete_job(self, *, job_id: int) -> bool:
        return await complete_job(self._pool, job_id=job_id)

    async def fail_job(
        self,
        *,
        job_id: int,
        error: str,
        permanent: bool = False,
    ) -> JobStatus | None:
        return await fail_job(
            self._pool,
            job_id=job_id,
            error=error,
            permanent=permanent,
        )

    async def get_source_document(self, doc_id: str) -> SourceDocumentRecord | None:
        """Fetch a document from `source_documents` for indexing."""
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT
                    doc_id,
                    kb_id,
                    source_id,
                    source_type,
                    external_id,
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
                    updated_at
                FROM source_documents
                WHERE doc_id = %s
                """,
                (doc_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            return SourceDocumentRecord.model_validate(row)

    async def replace_version_sections(
        self,
        *,
        doc_id: str,
        doc_version: int,
        sections: Sequence[SectionRecord],
    ) -> int:
        """Atomically stage Parent sections for `(doc_id, doc_version)` without touching older rows.

        Deletes any leftover rows from a previously failed attempt of the SAME
        `doc_version`, then inserts all new `SectionRecord`s in one transaction.
        """
        if any(
            sec.kb_id != self.kb_id or sec.doc_id != doc_id or sec.doc_version != doc_version
            for sec in sections
        ):
            raise ValueError("Section does not match target knowledge base/document/version")
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                DELETE FROM doc_sections
                WHERE doc_id = %s AND doc_version = %s
                """,
                (doc_id, doc_version),
            )

            if not sections:
                return 0

            params = [
                (
                    sec.section_id,
                    sec.doc_id,
                    sec.doc_version,
                    sec.section_order,
                    sec.heading_path,
                    sec.heading_anchor,
                    sec.section_url,
                    sec.content,
                    sec.code_summary,
                    sec.token_count,
                    Jsonb(sec.attribution.model_dump()) if sec.attribution else None,
                )
                for sec in sections
            ]
            await cur.executemany(
                """
                INSERT INTO doc_sections (
                    section_id,
                    doc_id,
                    doc_version,
                    section_order,
                    heading_path,
                    heading_anchor,
                    section_url,
                    content,
                    code_summary,
                    token_count,
                    attribution
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                params,
            )
            return len(params)

    async def commit_indexed_version(self, *, doc_id: str, doc_version: int) -> bool:
        """Advance `source_documents.indexed_version` atomically (ADR-002 commit point).

        Uses ONLY `UPDATE (indexed_version, updated_at)` permitted for `indexer_role`.
        """
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE source_documents
                SET indexed_version = %s,
                    updated_at      = NOW()
                WHERE doc_id = %s
                  AND indexed_version < %s
                """,
                (doc_version, doc_id, doc_version),
            )
            return cur.rowcount == 1

    async def commit_deleted_version(self, *, doc_id: str, doc_version: int) -> bool:
        """Record `indexed_version` after deleting a document's vectors and sections.

        Uses ONLY `UPDATE (indexed_version, updated_at)` permitted for `indexer_role`
        and guards with `AND is_deleted = TRUE` against concurrent revival.
        """
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE source_documents
                SET indexed_version = GREATEST(indexed_version, %s),
                    updated_at      = NOW()
                WHERE doc_id = %s
                  AND is_deleted = TRUE
                """,
                (doc_version, doc_id),
            )
            return cur.rowcount == 1

    async def delete_old_sections(self, *, doc_id: str, keep_version: int) -> int:
        """Remove superseded `doc_sections` strictly AFTER the commit point."""
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                DELETE FROM doc_sections
                WHERE doc_id = %s
                  AND doc_version < %s
                """,
                (doc_id, keep_version),
            )
            return int(cur.rowcount)

    async def delete_all_sections(self, *, doc_id: str) -> int:
        """Delete all `doc_sections` rows belonging to a deleted document."""
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                DELETE FROM doc_sections
                WHERE doc_id = %s
                """,
                (doc_id,),
            )
            return int(cur.rowcount)
