"""Async PostgreSQL connection pool and durable index_jobs queue helpers.

Implements the Claim-Check queue contract in docs/contracts.md Section 3.2:
- Transactional job enqueue with edit coalescing (`ON CONFLICT ... WHERE status = 'pending'`)
- Atomic claiming via `FOR UPDATE SKIP LOCKED` with stale-lease recovery
- Exponential backoff retries with superseded-job conflict handling and dead-lettering
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from psycopg import AsyncConnection, errors
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from shared.contracts import IndexJob, JobStatus, JobType
from shared.logging import get_logger

__all__ = [
    "DatabasePool",
    "IndexJob",
    "claim_next_job",
    "complete_job",
    "enqueue_job",
    "fail_job",
    "heartbeat_job",
]

logger = get_logger(__name__)

_MAX_ERROR_CHARS = 4000


class DatabasePool:
    """Thin async wrapper around psycopg's AsyncConnectionPool."""

    def __init__(
        self,
        dsn: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
        timeout: float = 30.0,
    ) -> None:
        self._pool: AsyncConnectionPool[AsyncConnection[dict[str, Any]]] = AsyncConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            timeout=timeout,
            open=False,
            kwargs={"row_factory": dict_row, "autocommit": False},
        )
        self._is_open = False

    def scoped(self, kb_id: str) -> ScopedDatabasePool:
        return ScopedDatabasePool(self, kb_id)

    async def open(self, *, wait: bool = True, timeout: float = 30.0) -> None:
        if not self._is_open:
            await self._pool.open(wait=wait, timeout=timeout)
            self._is_open = True

    async def close(self) -> None:
        if self._is_open:
            await self._pool.close()
            self._is_open = False

    async def __aenter__(self) -> DatabasePool:
        await self.open()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection[dict[str, Any]]]:
        """Borrow a connection from the pool."""
        async with self._pool.connection() as conn:
            yield conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncConnection[dict[str, Any]]]:
        """Borrow a connection wrapped in a PostgreSQL transaction."""
        async with self._pool.connection() as conn, conn.transaction():
            yield conn

    async def healthcheck(self) -> bool:
        """Verify PostgreSQL connectivity with `SELECT 1`."""
        try:
            async with self.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT 1 AS ok")
                row = await cur.fetchone()
                return bool(row and row.get("ok") == 1)
        except Exception:
            logger.exception("PostgreSQL healthcheck failed")
            return False


class ScopedDatabasePool(DatabasePool):
    """Share a pool, but set transaction-local RLS context for every operation."""

    def __init__(self, parent: DatabasePool, kb_id: str) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", kb_id):
            raise ValueError("Invalid knowledge base ID")
        self.parent = parent.parent if isinstance(parent, ScopedDatabasePool) else parent
        self.kb_id = kb_id

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection[dict[str, Any]]]:
        async with self.parent.connection() as conn, conn.transaction():
            await conn.execute("SELECT set_config('app.kb_id', %s, true)", (self.kb_id,))
            yield conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncConnection[dict[str, Any]]]:
        async with self.connection() as conn:
            yield conn


async def require_knowledge_bases(pool: DatabasePool, kb_ids: list[str]) -> None:
    async with pool.connection() as conn:
        role = await (
            await conn.execute(
                """
            SELECT rolsuper OR rolbypassrls OR EXISTS (
                SELECT 1 FROM pg_class WHERE relnamespace = 'public'::regnamespace
                AND relname = ANY(%s::text[])
                AND relowner = (SELECT oid FROM pg_roles WHERE rolname=current_user)
            ) AS bypass
            FROM pg_roles WHERE rolname=current_user
        """,
                (
                    [
                        "source_documents",
                        "doc_sections",
                        "index_jobs",
                        "chat_messages",
                        "pending_questions",
                        "throttle_state",
                        "audit_log",
                    ],
                ),
            )
        ).fetchone()
        if role is None or role["bypass"]:
            raise RuntimeError(
                "Application role must not own KB tables or bypass row-level security"
            )
        rows = await (
            await conn.execute(
                "SELECT kb_id FROM knowledge_bases WHERE enabled AND kb_id = ANY(%s::text[])",
                (kb_ids,),
            )
        ).fetchall()
    if {row["kb_id"] for row in rows} != set(kb_ids):
        raise RuntimeError(
            "Knowledge bases not registered; run make migrate before starting services"
        )


@asynccontextmanager
async def _resolve_tx(
    target: DatabasePool | AsyncConnection[Any],
) -> AsyncIterator[AsyncConnection[Any]]:
    """Run inside a new transaction if given a pool, or reuse an existing connection."""
    if isinstance(target, DatabasePool):
        async with target.transaction() as conn:
            yield conn
    else:
        yield target


async def enqueue_job(
    target: DatabasePool | AsyncConnection[Any],
    *,
    doc_id: str,
    job_type: JobType,
    target_version: int,
    max_attempts: int = 5,
) -> IndexJob:
    """Enqueue or coalesce a pending index job for `doc_id`.

    Callers in `syncer` should pass their active `AsyncConnection` so updating
    `source_documents` and enqueueing `index_jobs` commit atomically.
    """
    sql = """
        INSERT INTO index_jobs (doc_id, job_type, target_version, status, max_attempts, run_after)
        VALUES (%s, %s, %s, 'pending', %s, NOW())
        ON CONFLICT (doc_id) WHERE status = 'pending'
        DO UPDATE SET
            job_type       = EXCLUDED.job_type,
            target_version = GREATEST(index_jobs.target_version, EXCLUDED.target_version),
            attempts       = CASE
                                 WHEN EXCLUDED.target_version > index_jobs.target_version THEN 0
                                 ELSE index_jobs.attempts
                             END,
            run_after      = NOW(),
            updated_at     = NOW()
        RETURNING
            job_id, doc_id, kb_id, job_type, target_version, status,
            attempts, max_attempts, run_after, locked_at, locked_by,
            last_error, created_at, updated_at
    """
    async with _resolve_tx(target) as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(sql, (doc_id, job_type.value, target_version, max_attempts))
        row = await cur.fetchone()
        if row is None:
            raise RuntimeError(f"Failed to enqueue index_job for doc_id={doc_id!r}")
        return IndexJob.model_validate(row)


async def claim_next_job(
    target: DatabasePool | AsyncConnection[Any],
    *,
    worker_id: str,
    lease_timeout_seconds: int = 600,
) -> IndexJob | None:
    """Atomically claim one due pending job or reclaim an expired processing lease."""
    sql = """
        WITH candidate AS (
            SELECT job_id
            FROM index_jobs
            WHERE (status = 'pending' AND run_after <= NOW())
               OR (status = 'processing' AND locked_at < NOW() - (%s * INTERVAL '1 second'))
            ORDER BY created_at ASC
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        UPDATE index_jobs j
        SET status     = 'processing',
            locked_at  = NOW(),
            locked_by  = %s,
            attempts   = j.attempts + 1,
            updated_at = NOW()
        FROM candidate c
        WHERE j.job_id = c.job_id
        RETURNING
            j.job_id, j.doc_id, j.kb_id, j.job_type, j.target_version, j.status,
            j.attempts, j.max_attempts, j.run_after, j.locked_at, j.locked_by,
            j.last_error, j.created_at, j.updated_at
    """
    async with _resolve_tx(target) as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(sql, (lease_timeout_seconds, worker_id))
        row = await cur.fetchone()
        if row is None:
            return None
        return IndexJob.model_validate(row)


async def heartbeat_job(
    target: DatabasePool | AsyncConnection[Any],
    *,
    job_id: int,
    worker_id: str,
) -> bool:
    """Refresh `locked_at` for an in-flight job to prevent lease expiry during long indexing."""
    sql = """
        UPDATE index_jobs
        SET locked_at  = NOW(),
            updated_at = NOW()
        WHERE job_id = %s
          AND status = 'processing'
          AND locked_by = %s
    """
    async with _resolve_tx(target) as conn, conn.cursor() as cur:
        await cur.execute(sql, (job_id, worker_id))
        return cur.rowcount == 1


async def complete_job(
    target: DatabasePool | AsyncConnection[Any],
    *,
    job_id: int,
) -> bool:
    """Mark a processing job as completed."""
    sql = """
        UPDATE index_jobs
        SET status     = 'done',
            locked_at  = NULL,
            locked_by  = NULL,
            last_error = NULL,
            updated_at = NOW()
        WHERE job_id = %s
    """
    async with _resolve_tx(target) as conn, conn.cursor() as cur:
        await cur.execute(sql, (job_id,))
        return cur.rowcount == 1


async def fail_job(
    target: DatabasePool | AsyncConnection[Any],
    *,
    job_id: int,
    error: str,
    permanent: bool = False,
) -> JobStatus | None:
    """Retry a job with exponential backoff or dead-letter it on max attempts.

    Handles `uq_index_jobs_pending_doc` collisions per Section 3.2 #3: if a newer
    `pending` job for the same `doc_id` arrived while this job was `processing`,
    the superseded retry row is discarded via DELETE and `None` is returned.
    """
    truncated_error = error[:_MAX_ERROR_CHARS]

    async with _resolve_tx(target) as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT job_id, doc_id, attempts, max_attempts
                FROM index_jobs
                WHERE job_id = %s
                FOR UPDATE
                """,
                (job_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None

            attempts = int(row["attempts"])
            max_attempts = int(row["max_attempts"])
            doc_id = str(row["doc_id"])

            if permanent or attempts >= max_attempts:
                await cur.execute(
                    """
                    UPDATE index_jobs
                    SET status     = 'failed',
                        locked_at  = NULL,
                        locked_by  = NULL,
                        last_error = %s,
                        updated_at = NOW()
                    WHERE job_id = %s
                    """,
                    (truncated_error, job_id),
                )
                return JobStatus.FAILED

        try:
            async with conn.transaction(), conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE index_jobs
                    SET status     = 'pending',
                        locked_at  = NULL,
                        locked_by  = NULL,
                        run_after  = NOW() + (30 * POWER(2, GREATEST(attempts - 1, 0))) * INTERVAL '1 second',
                        last_error = %s,
                        updated_at = NOW()
                    WHERE job_id = %s
                    """,
                    (truncated_error, job_id),
                )
            return JobStatus.PENDING
        except errors.UniqueViolation:
            logger.info(
                "Discarding superseded retry job because a newer pending job already exists",
                extra={"job_id": job_id, "doc_id": doc_id},
            )
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM index_jobs WHERE job_id = %s", (job_id,))
            return None
