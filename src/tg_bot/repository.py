"""PostgreSQL repository strictly scoped to `bot_role` least-privilege grants.

Allowed table operations (docs/contracts.md Section 3.3):
- `source_documents`, `doc_sections`: SELECT only (version-pinned & non-deleted)
- `chat_messages`, `pending_questions`, `throttle_state`: SELECT, INSERT, UPDATE, DELETE
- `audit_log`: append-only (SELECT, INSERT only — NEVER UPDATE or DELETE)
- `index_jobs`: NEVER accessed
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from shared.contracts import (
    AuditEventType,
    DocKind,
    PendingQuestion,
    PendingQuestionStatus,
    SourceAttribution,
)
from shared.db import DatabasePool


def utc_now() -> datetime:
    """Default UTC wall-clock provider (injectable for deterministic tests)."""
    return datetime.now(UTC)


_TERMINAL_PENDING_STATUSES: frozenset[PendingQuestionStatus] = frozenset(
    {
        PendingQuestionStatus.ANSWERED,
        PendingQuestionStatus.SHADOW_LOGGED,
        PendingQuestionStatus.RESOLVED_BY_HUMAN,
        PendingQuestionStatus.SKIPPED,
        PendingQuestionStatus.DELETED,
        PendingQuestionStatus.EXPIRED,
    }
)


class ParentSectionRecord(BaseModel):
    """Active parent section joined with its `source_documents` metadata."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = "default"
    attribution: SourceAttribution | None = None
    section_id: UUID
    doc_id: str
    doc_version: int
    section_order: int
    heading_path: list[str] = Field(default_factory=list)
    heading_anchor: str | None = None
    section_url: str | None = None
    content: str
    code_summary: str | None = None
    token_count: int
    title: str
    source_url: str | None = None
    folder_path: str = ""
    doc_kind: DocKind
    language: str | None = None


class ChatMessageRecord(BaseModel):
    """Stored Telegram chat message row from `chat_messages`."""

    model_config = ConfigDict(frozen=True)

    id: int | None = None
    chat_id: int
    thread_id: int = 0
    message_id: int
    reply_to_message_id: int | None = None
    user_id: int | None = None
    username: str | None = None
    is_bot: bool = False
    text: str
    is_deleted: bool = False
    created_at: datetime


class ThrottleRecord(BaseModel):
    """Snapshot of a single `throttle_state` scope row."""

    model_config = ConfigDict(frozen=True)

    scope_key: str
    last_reply_at: datetime | None = None
    window_start_at: datetime
    window_count: int = 0
    updated_at: datetime


class AuditLogEntry(BaseModel):
    """Append-only event payload written to `audit_log`."""

    model_config = ConfigDict(frozen=True)

    event_type: AuditEventType
    chat_id: int | None = None
    thread_id: int = 0
    trigger_message_id: int | None = None
    question_text: str | None = None
    answer_html: str | None = None
    cited_doc_ids: list[str] = Field(default_factory=list)
    cited_section_ids: list[UUID] = Field(default_factory=list)
    scores: dict[str, Any] = Field(default_factory=dict)
    model_usage: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int | None = None


@dataclass(frozen=True, slots=True)
class ClaimedPendingQuestion:
    """A due `pending_questions` row claimed for judging alongside its `created_at`."""

    question: PendingQuestion
    created_at: datetime


class BotRepository:
    """Async PostgreSQL data access layer for `tg-bot`."""

    def __init__(
        self,
        pool: DatabasePool,
        *,
        kb_id: str = "default",
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.kb_id = kb_id
        self._pool = pool.scoped(kb_id)
        self._clock = clock

    # ------------------------------------------------------------------
    # Knowledge Base (strictly READ-ONLY)
    # ------------------------------------------------------------------

    async def fetch_parent_sections(
        self,
        section_ids: Sequence[UUID],
    ) -> list[ParentSectionRecord]:
        """Fetch active parent sections preserving caller order.

        Enforces read-side atomic consistency:
        `doc_sections.doc_version = source_documents.indexed_version` and
        `source_documents.is_deleted = FALSE`.
        """
        if not section_ids:
            return []

        unique_ordered = list(dict.fromkeys(section_ids))
        sql = """
            SELECT
                s.kb_id,
                s.attribution,
                s.section_id,
                s.doc_id,
                s.doc_version,
                s.section_order,
                s.heading_path,
                s.heading_anchor,
                s.section_url,
                s.content,
                s.code_summary,
                s.token_count,
                d.title,
                d.source_url,
                d.folder_path,
                d.doc_kind,
                d.language
            FROM doc_sections s
            JOIN source_documents d ON d.doc_id = s.doc_id
            WHERE s.section_id = ANY(%s::uuid[])
              AND s.doc_version = d.indexed_version
              AND d.is_deleted = FALSE
        """
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, (unique_ordered,))
            rows = await cur.fetchall()

        by_id: dict[UUID, ParentSectionRecord] = {}
        for row in rows:
            record = ParentSectionRecord.model_validate(row)
            by_id[record.section_id] = record

        return [by_id[sid] for sid in unique_ordered if sid in by_id]

    # ------------------------------------------------------------------
    # chat_messages
    # ------------------------------------------------------------------

    async def save_chat_message(
        self,
        *,
        chat_id: int,
        thread_id: int,
        message_id: int,
        text: str,
        user_id: int | None = None,
        username: str | None = None,
        reply_to_message_id: int | None = None,
        is_bot: bool = False,
        created_at: datetime | None = None,
    ) -> ChatMessageRecord:
        """Insert or update (on edit) a Telegram message in `chat_messages`."""
        ts = created_at or self._clock()
        sql = """
            INSERT INTO chat_messages (
                chat_id, thread_id, message_id, reply_to_message_id,
                user_id, username, is_bot, text, is_deleted, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, FALSE, %s)
            ON CONFLICT (chat_id, message_id)
            DO UPDATE SET
                text       = EXCLUDED.text,
                username   = COALESCE(EXCLUDED.username, chat_messages.username),
                is_deleted = FALSE
            RETURNING
                id, chat_id, thread_id, message_id, reply_to_message_id,
                user_id, username, is_bot, text, is_deleted, created_at
        """
        async with self._pool.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                sql,
                (
                    chat_id,
                    thread_id,
                    message_id,
                    reply_to_message_id,
                    user_id,
                    username,
                    is_bot,
                    text,
                    ts,
                ),
            )
            row = await cur.fetchone()
            if row is None:
                raise RuntimeError(
                    f"Failed to upsert chat_message chat_id={chat_id} message_id={message_id}"
                )
            return ChatMessageRecord.model_validate(row)

    async def mark_chat_message_deleted(
        self,
        *,
        chat_id: int,
        message_id: int,
    ) -> bool:
        """Mark a message in `chat_messages` as deleted."""
        sql = """
            UPDATE chat_messages
            SET is_deleted = TRUE
            WHERE chat_id = %s AND message_id = %s
        """
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(sql, (chat_id, message_id))
            return cur.rowcount == 1

    async def fetch_recent_messages(
        self,
        *,
        chat_id: int,
        thread_id: int,
        limit: int = 20,
        before_message_id: int | None = None,
    ) -> list[ChatMessageRecord]:
        """Fetch recent non-deleted messages in `(chat_id, thread_id)` in chronological order."""
        if limit <= 0:
            return []

        if before_message_id is not None:
            sql = """
                SELECT
                    id, chat_id, thread_id, message_id, reply_to_message_id,
                    user_id, username, is_bot, text, is_deleted, created_at
                FROM chat_messages
                WHERE chat_id = %s
                  AND thread_id = %s
                  AND is_deleted = FALSE
                  AND message_id < %s
                ORDER BY created_at DESC, message_id DESC
                LIMIT %s
            """
            params: tuple[Any, ...] = (chat_id, thread_id, before_message_id, limit)
        else:
            sql = """
                SELECT
                    id, chat_id, thread_id, message_id, reply_to_message_id,
                    user_id, username, is_bot, text, is_deleted, created_at
                FROM chat_messages
                WHERE chat_id = %s
                  AND thread_id = %s
                  AND is_deleted = FALSE
                ORDER BY created_at DESC, message_id DESC
                LIMIT %s
            """
            params = (chat_id, thread_id, limit)

        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            rows = await cur.fetchall()

        records = [ChatMessageRecord.model_validate(row) for row in rows]
        records.reverse()
        return records

    async def fetch_messages_after(
        self,
        *,
        chat_id: int,
        thread_id: int,
        after_message_id: int,
        after_created_at: datetime | None = None,
        limit: int = 50,
    ) -> list[ChatMessageRecord]:
        """Fetch non-deleted messages posted after `after_message_id` in `(chat_id, thread_id)`."""
        if limit <= 0:
            return []

        if after_created_at is not None:
            sql = """
                SELECT
                    id, chat_id, thread_id, message_id, reply_to_message_id,
                    user_id, username, is_bot, text, is_deleted, created_at
                FROM chat_messages
                WHERE chat_id = %s
                  AND thread_id = %s
                  AND is_deleted = FALSE
                  AND message_id > %s
                  AND created_at >= %s
                ORDER BY created_at ASC, message_id ASC
                LIMIT %s
            """
            params: tuple[Any, ...] = (
                chat_id,
                thread_id,
                after_message_id,
                after_created_at,
                limit,
            )
        else:
            sql = """
                SELECT
                    id, chat_id, thread_id, message_id, reply_to_message_id,
                    user_id, username, is_bot, text, is_deleted, created_at
                FROM chat_messages
                WHERE chat_id = %s
                  AND thread_id = %s
                  AND is_deleted = FALSE
                  AND message_id > %s
                ORDER BY created_at ASC, message_id ASC
                LIMIT %s
            """
            params = (chat_id, thread_id, after_message_id, limit)

        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            rows = await cur.fetchall()

        return [ChatMessageRecord.model_validate(row) for row in rows]

    async def prune_old_chat_messages(self, *, retention_hours: int) -> int:
        """Delete `chat_messages` older than `retention_hours` relative to `clock()`."""
        cutoff = self._clock() - timedelta(hours=retention_hours)
        sql = "DELETE FROM chat_messages WHERE created_at < %s"
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(sql, (cutoff,))
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # pending_questions
    # ------------------------------------------------------------------

    async def create_pending_question(
        self,
        *,
        chat_id: int,
        thread_id: int,
        trigger_message_id: int,
        merged_message_ids: Sequence[int],
        user_id: int,
        question_text: str,
        due_at: datetime,
        debounce_until: datetime | None = None,
        expires_at: datetime | None = None,
        snooze_count: int = 0,
        status: PendingQuestionStatus = PendingQuestionStatus.WAITING_HUMAN,
        top_retrieval_score: float | None = None,
        retrieved_section_ids: Sequence[UUID] = (),
        triage_confidence: float | None = None,
        triage_reason: str | None = None,
        created_at: datetime | None = None,
    ) -> PendingQuestion:
        """Persist a new `pending_questions` row (idempotent on `(chat_id, trigger_message_id)`)."""
        now = created_at or self._clock()
        resolved_debounce = debounce_until or now
        merged_ids = list(merged_message_ids) if merged_message_ids else [trigger_message_id]
        section_ids = list(retrieved_section_ids)

        sql = """
            INSERT INTO pending_questions (
                chat_id, thread_id, trigger_message_id, merged_message_ids,
                user_id, question_text, status, top_retrieval_score,
                retrieved_section_ids, triage_confidence, triage_reason,
                debounce_until, due_at, expires_at, snooze_count, created_at, updated_at
            )
            VALUES (
                %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s::uuid[], %s, %s,
                %s, %s, %s, %s, %s, %s
            )
            ON CONFLICT (chat_id, trigger_message_id)
            DO UPDATE SET
                merged_message_ids    = EXCLUDED.merged_message_ids,
                question_text         = EXCLUDED.question_text,
                status                = EXCLUDED.status,
                top_retrieval_score   = EXCLUDED.top_retrieval_score,
                retrieved_section_ids = EXCLUDED.retrieved_section_ids,
                triage_confidence     = EXCLUDED.triage_confidence,
                triage_reason         = EXCLUDED.triage_reason,
                debounce_until        = EXCLUDED.debounce_until,
                due_at                = EXCLUDED.due_at,
                expires_at            = EXCLUDED.expires_at,
                snooze_count          = EXCLUDED.snooze_count,
                updated_at            = EXCLUDED.updated_at
            RETURNING
                id, kb_id, chat_id, thread_id, trigger_message_id, merged_message_ids,
                user_id, question_text, status, top_retrieval_score,
                retrieved_section_ids, triage_confidence, triage_reason,
                debounce_until, due_at, expires_at, snooze_count, bot_reply_message_id
        """
        async with self._pool.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                sql,
                (
                    chat_id,
                    thread_id,
                    trigger_message_id,
                    merged_ids,
                    user_id,
                    question_text,
                    status.value,
                    top_retrieval_score,
                    section_ids,
                    triage_confidence,
                    triage_reason,
                    resolved_debounce,
                    due_at,
                    expires_at,
                    snooze_count,
                    now,
                    now,
                ),
            )
            row = await cur.fetchone()
            if row is None:
                raise RuntimeError(
                    f"Failed to create pending_question chat_id={chat_id} msg={trigger_message_id}"
                )
            return PendingQuestion.model_validate(row)

    async def update_pending_question_text(
        self,
        *,
        chat_id: int,
        message_id: int,
        new_text: str,
    ) -> PendingQuestion | None:
        """Update `question_text` on an active `pending_questions` row after `edited_message`.

        When the pending question was formed from multiple merged messages, rebuilds
        `question_text` cleanly from the current `chat_messages` rows for `merged_message_ids`.
        """
        now = self._clock()
        select_sql = """
            SELECT id, trigger_message_id, merged_message_ids
            FROM pending_questions
            WHERE chat_id = %s
              AND status IN ('debouncing', 'waiting_human')
              AND (trigger_message_id = %s OR %s = ANY(merged_message_ids))
            ORDER BY id DESC
            LIMIT 1
            FOR UPDATE
        """
        update_sql = """
            UPDATE pending_questions
            SET question_text = %s,
                updated_at    = %s
            WHERE id = %s
            RETURNING
                id, kb_id, chat_id, thread_id, trigger_message_id, merged_message_ids,
                user_id, question_text, status, top_retrieval_score,
                retrieved_section_ids, triage_confidence, triage_reason,
                debounce_until, due_at, expires_at, snooze_count, bot_reply_message_id
        """
        async with self._pool.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(select_sql, (chat_id, message_id, message_id))
            target = await cur.fetchone()
            if target is None:
                return None

            question_id = int(target["id"])
            merged_ids = [int(mid) for mid in (target["merged_message_ids"] or [])]

            resolved_text = new_text
            if len(merged_ids) > 1:
                await cur.execute(
                    """
                    SELECT message_id, text
                    FROM chat_messages
                    WHERE chat_id = %s AND message_id = ANY(%s::bigint[])
                    ORDER BY message_id ASC
                    """,
                    (chat_id, merged_ids),
                )
                msg_rows = await cur.fetchall()
                parts = [
                    new_text if int(r["message_id"]) == message_id else str(r["text"])
                    for r in msg_rows
                ]
                if parts:
                    resolved_text = "\n".join(p.strip() for p in parts if p.strip())

            await cur.execute(update_sql, (resolved_text, now, question_id))
            updated = await cur.fetchone()
            return PendingQuestion.model_validate(updated) if updated is not None else None

    async def fetch_due_debouncing_questions(
        self,
        *,
        limit: int = 10,
    ) -> list[PendingQuestion]:
        """Fetch DB-persisted `debouncing` questions whose `debounce_until <= now`."""
        now = self._clock()
        sql = """
            SELECT
                id, kb_id, chat_id, thread_id, trigger_message_id, merged_message_ids,
                user_id, question_text, status, top_retrieval_score,
                retrieved_section_ids, triage_confidence, triage_reason,
                debounce_until, due_at, expires_at, snooze_count, bot_reply_message_id
            FROM pending_questions
            WHERE status = 'debouncing'
              AND debounce_until <= %s
            ORDER BY debounce_until ASC
            LIMIT %s
        """
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, (now, limit))
            rows = await cur.fetchall()

        return [PendingQuestion.model_validate(row) for row in rows]

    async def claim_due_waiting_questions(
        self,
        *,
        limit: int = 10,
        lease_timeout_seconds: int = 120,
    ) -> list[ClaimedPendingQuestion]:
        """Atomically claim due `waiting_human` rows (and stale `judging` leases) for judging."""
        now = self._clock()
        stale_before = now - timedelta(seconds=lease_timeout_seconds)
        sql = """
            WITH candidate AS (
                SELECT id
                FROM pending_questions
                WHERE (status = 'waiting_human' AND due_at <= %s)
                   OR (status = 'judging' AND locked_at < %s)
                ORDER BY due_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT %s
            )
            UPDATE pending_questions pq
            SET status     = 'judging',
                locked_at  = %s,
                updated_at = %s
            FROM candidate c
            WHERE pq.id = c.id
            RETURNING
                pq.id, pq.kb_id, pq.chat_id, pq.thread_id,
                pq.trigger_message_id, pq.merged_message_ids,
                pq.user_id, pq.question_text, pq.status, pq.top_retrieval_score,
                pq.retrieved_section_ids, pq.triage_confidence, pq.triage_reason,
                pq.debounce_until, pq.due_at, pq.expires_at, pq.snooze_count,
                pq.bot_reply_message_id, pq.created_at
        """
        async with self._pool.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, (now, stale_before, limit, now, now))
            rows = await cur.fetchall()

        claimed: list[ClaimedPendingQuestion] = []
        for row in rows:
            created_at = row["created_at"]
            if not isinstance(created_at, datetime):
                created_at = now
            claimed.append(
                ClaimedPendingQuestion(
                    question=PendingQuestion.model_validate(row),
                    created_at=created_at,
                )
            )
        return claimed

    async def transition_debouncing_to_waiting(
        self,
        *,
        question_id: int,
        top_retrieval_score: float,
        retrieved_section_ids: Sequence[UUID],
        triage_confidence: float,
        triage_reason: str,
        due_at: datetime,
        expires_at: datetime | None = None,
    ) -> bool:
        """Promote a DB `debouncing` row into `waiting_human` after Stage 1–2 pass."""
        now = self._clock()
        sql = """
            UPDATE pending_questions
            SET status                = 'waiting_human',
                top_retrieval_score   = %s,
                retrieved_section_ids = %s::uuid[],
                triage_confidence     = %s,
                triage_reason         = %s,
                due_at                = %s,
                expires_at            = COALESCE(%s, expires_at),
                locked_at             = NULL,
                updated_at            = %s
            WHERE id = %s AND status = 'debouncing'
        """
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(
                sql,
                (
                    top_retrieval_score,
                    list(retrieved_section_ids),
                    triage_confidence,
                    triage_reason,
                    due_at,
                    expires_at,
                    now,
                    question_id,
                ),
            )
            return cur.rowcount == 1

    async def snooze_pending_question(
        self,
        *,
        question_id: int,
        new_due_at: datetime,
        reason: str | None = None,
    ) -> bool:
        """Return a `judging` question to `waiting_human`, incrementing DB `snooze_count`."""
        now = self._clock()
        sql = """
            UPDATE pending_questions
            SET status        = 'waiting_human',
                due_at        = %s,
                snooze_count  = snooze_count + 1,
                locked_at     = NULL,
                triage_reason = COALESCE(%s, triage_reason),
                updated_at    = %s
            WHERE id = %s AND status = 'judging'
        """
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(sql, (new_due_at, reason, now, question_id))
            return cur.rowcount == 1

    async def mark_pending_question_status(
        self,
        *,
        question_id: int,
        status: PendingQuestionStatus,
        bot_reply_message_id: int | None = None,
        triage_reason: str | None = None,
    ) -> bool:
        """Transition a `pending_questions` row to a target status."""
        now = self._clock()
        resolved_at = now if status in _TERMINAL_PENDING_STATUSES else None
        sql = """
            UPDATE pending_questions
            SET status               = %s,
                locked_at            = NULL,
                resolved_at          = COALESCE(%s, resolved_at),
                bot_reply_message_id = COALESCE(%s, bot_reply_message_id),
                triage_reason        = COALESCE(%s, triage_reason),
                updated_at           = %s
            WHERE id = %s
        """
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(
                sql,
                (
                    status.value,
                    resolved_at,
                    bot_reply_message_id,
                    triage_reason,
                    now,
                    question_id,
                ),
            )
            return cur.rowcount == 1

    async def expire_overdue_questions(self, *, ttl_seconds: int) -> int:
        """Mark active `pending_questions` past `expires_at` (or fallback TTL) as `expired`."""
        now = self._clock()
        sql = """
            UPDATE pending_questions
            SET status      = 'expired',
                locked_at   = NULL,
                resolved_at = %s,
                updated_at  = %s
            WHERE status IN ('debouncing', 'waiting_human', 'judging')
              AND COALESCE(expires_at, created_at + make_interval(secs => %s)) <= %s
        """
        async with self._pool.transaction() as conn, conn.cursor() as cur:
            await cur.execute(sql, (now, now, float(ttl_seconds), now))
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # throttle_state
    # ------------------------------------------------------------------

    async def get_throttle_state(self, scope_key: str) -> ThrottleRecord | None:
        """Read current throttle counters/timestamps for `scope_key`."""
        sql = """
            SELECT scope_key, last_reply_at, window_start_at, window_count, updated_at
            FROM throttle_state
            WHERE scope_key = %s
        """
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, (scope_key,))
            row = await cur.fetchone()
            return ThrottleRecord.model_validate(row) if row is not None else None

    async def record_throttle_hit(
        self,
        *,
        scope_key: str,
        window_seconds: int = 3600,
        now: datetime | None = None,
    ) -> ThrottleRecord:
        """Atomically record a bot reply in `throttle_state` with sliding/fixed window reset."""
        ts = now or self._clock()
        window_cutoff = ts - timedelta(seconds=window_seconds)
        sql = """
            INSERT INTO throttle_state (
                scope_key, last_reply_at, window_start_at, window_count, updated_at
            )
            VALUES (%s, %s, %s, 1, %s)
            ON CONFLICT (kb_id, scope_key)
            DO UPDATE SET
                last_reply_at   = EXCLUDED.last_reply_at,
                window_start_at = CASE
                                      WHEN throttle_state.window_start_at <= %s
                                          THEN EXCLUDED.window_start_at
                                      ELSE throttle_state.window_start_at
                                  END,
                window_count    = CASE
                                      WHEN throttle_state.window_start_at <= %s
                                          THEN 1
                                      ELSE throttle_state.window_count + 1
                                  END,
                updated_at      = EXCLUDED.updated_at
            RETURNING scope_key, last_reply_at, window_start_at, window_count, updated_at
        """
        async with self._pool.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, (scope_key, ts, ts, ts, window_cutoff, window_cutoff))
            row = await cur.fetchone()
            if row is None:
                raise RuntimeError(f"Failed to upsert throttle_state for scope_key={scope_key!r}")
            return ThrottleRecord.model_validate(row)

    # ------------------------------------------------------------------
    # audit_log (strictly APPEND-ONLY: INSERT / SELECT only)
    # ------------------------------------------------------------------

    async def insert_audit_log(self, entry: AuditLogEntry) -> int:
        """Append an immutable decision/audit event row into `audit_log`."""
        now = self._clock()
        sql = """
            INSERT INTO audit_log (
                event_type, chat_id, thread_id, trigger_message_id,
                question_text, answer_html, cited_doc_ids, cited_section_ids,
                scores, model_usage, latency_ms, created_at
            )
            VALUES (
                %s, %s, %s, %s,
                %s, %s, %s, %s::uuid[],
                %s, %s, %s, %s
            )
            RETURNING id
        """
        async with self._pool.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                sql,
                (
                    entry.event_type.value,
                    entry.chat_id,
                    entry.thread_id,
                    entry.trigger_message_id,
                    entry.question_text,
                    entry.answer_html,
                    entry.cited_doc_ids,
                    entry.cited_section_ids,
                    Jsonb(entry.scores),
                    Jsonb(entry.model_usage),
                    entry.latency_ms,
                    now,
                ),
            )
            row = await cur.fetchone()
            if row is None:
                raise RuntimeError(f"Failed to insert audit_log entry {entry.event_type.value}")
            return int(row["id"])
