"""5-minute Passive Watcher state machine for team Telegram chats."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from shared.config import RetrievalConfig, TelegramConfig
from shared.contracts import (
    AuditEventType,
    JudgeResult,
    PendingQuestion,
    PendingQuestionStatus,
    TriageResult,
)
from shared.llm import LLMClient, LLMUsage
from shared.logging import get_logger
from tg_bot.debouncer import DebouncedBatch
from tg_bot.formatter import format_rag_answer
from tg_bot.prompts import build_judge_messages, build_triage_messages
from tg_bot.rag import RAGPipeline, RetrievalResult
from tg_bot.repository import (
    AuditLogEntry,
    BotRepository,
    ChatMessageRecord,
    utc_now,
)
from tg_bot.shadow import ShadowModeHandler, ShadowReport
from tg_bot.throttler import Throttler

logger = get_logger(__name__)


class ReplySendResult(BaseModel):
    """Outcome of sending a threaded Telegram reply."""

    model_config = ConfigDict(frozen=True)

    sent: bool
    first_message_id: int | None = None
    target_deleted: bool = False
    error: str | None = None


class ReplySender(Protocol):
    """Abstract threaded Telegram reply sender (mockable in unit tests)."""

    async def send_reply(
        self,
        *,
        chat_id: int,
        thread_id: int,
        reply_to_message_id: int,
        html_chunks: Sequence[str],
    ) -> ReplySendResult: ...


def passes_stage0_filter(text: str, *, min_chars: int = 8) -> tuple[bool, str]:
    """Cheap deterministic Stage 0 rule pre-filter (zero Qdrant / LLM cost)."""
    cleaned = text.strip()
    if not cleaned:
        return False, "empty"
    if cleaned.startswith("/"):
        return False, "command"
    if len(cleaned) < min_chars:
        return False, "too_short"
    if not any(ch.isalnum() for ch in cleaned):
        return False, "no_alnum"
    return True, ""


def _usage_to_dict(
    *,
    triage_usage: LLMUsage | None = None,
    judge_usage: LLMUsage | None = None,
    answer_usage: LLMUsage | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if triage_usage is not None:
        out["triage"] = triage_usage.model_dump()
    if judge_usage is not None:
        out["judge"] = judge_usage.model_dump()
    if answer_usage is not None:
        out["answer"] = answer_usage.model_dump()
    return out


def _config_int(cfg: object, attr: str, default: int) -> int:
    raw: object = getattr(cfg, attr, default)
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else default


class PassiveWatcher:
    """Delayed 5-minute Passive Watcher pipeline (Stages 0 through 5)."""

    def __init__(
        self,
        *,
        config: TelegramConfig,
        retrieval_config: RetrievalConfig,
        repository: BotRepository,
        rag: RAGPipeline,
        llm: LLMClient,
        throttler: Throttler,
        shadow_handler: ShadowModeHandler,
        reply_sender: ReplySender,
        kb_id: str = "default",
        clock: Callable[[], datetime] = utc_now,
        question_ttl_seconds: int | None = None,
        snooze_seconds: int | None = None,
        max_snoozes: int | None = None,
        active_discussion_window_seconds: int | None = None,
        min_message_chars: int | None = None,
    ) -> None:
        self.kb_id = kb_id
        self._config = config
        self._retrieval_config = retrieval_config
        self._repository = repository
        self._rag = rag
        self._llm = llm
        self._throttler = throttler
        self._shadow_handler = shadow_handler
        self._reply_sender = reply_sender
        self._clock = clock
        self._allowed_chat_ids: frozenset[int] = frozenset(config.allowed_chat_ids)
        default_ttl = _config_int(
            config,
            "question_ttl_seconds",
            max(config.passive_delay_seconds * 3, 900),
        )
        self._question_ttl_seconds = (
            question_ttl_seconds if question_ttl_seconds is not None else default_ttl
        )
        default_snooze_s = _config_int(config, "snooze_seconds", 120)
        self._snooze_seconds = max(
            0,
            snooze_seconds if snooze_seconds is not None else default_snooze_s,
        )
        default_max_snoozes = _config_int(config, "max_snoozes", 1)
        self._max_snoozes = max(
            0,
            max_snoozes if max_snoozes is not None else default_max_snoozes,
        )
        self._active_discussion_window_seconds = max(
            0,
            active_discussion_window_seconds
            if active_discussion_window_seconds is not None
            else config.active_discussion_window_seconds,
        )
        self._min_message_chars = max(
            1, min_message_chars if min_message_chars is not None else config.min_message_chars
        )
        self._last_prune_at: datetime | None = None

    # ------------------------------------------------------------------
    # Stages 0, 1, 2: Intake after debouncer flush
    # ------------------------------------------------------------------

    async def handle_debounced_batch(self, batch: DebouncedBatch) -> PendingQuestion | None:
        """Process a debounced author burst through Stages 0 -> 1 -> 2."""
        if self._config.resolve_kb(batch.chat_id, batch.thread_id) != self.kb_id:
            return None

        passed, _ = passes_stage0_filter(batch.text, min_chars=self._min_message_chars)
        if not passed:
            return None

        return await self._evaluate_and_enqueue(
            chat_id=batch.chat_id,
            thread_id=batch.thread_id,
            user_id=batch.user_id,
            trigger_message_id=batch.trigger_message_id,
            merged_message_ids=batch.merged_message_ids,
            question_text=batch.text,
            debounce_until=batch.last_at,
            existing_question_id=None,
        )

    async def _evaluate_and_enqueue(
        self,
        *,
        chat_id: int,
        thread_id: int,
        user_id: int,
        trigger_message_id: int,
        merged_message_ids: Sequence[int],
        question_text: str,
        debounce_until: datetime,
        existing_question_id: int | None,
    ) -> PendingQuestion | None:
        if self._config.resolve_kb(chat_id, thread_id) != self.kb_id:
            return None
        started_ns = time.monotonic_ns()

        recent_messages = await self._repository.fetch_recent_messages(
            chat_id=chat_id,
            thread_id=thread_id,
            limit=self._config.max_context_messages,
            before_message_id=trigger_message_id,
        )

        # Stage 1: initial retrieval gate precedes planning and classification chat calls.
        retrieval = await self._rag.retrieve(question_text, recent_messages=recent_messages)
        threshold = self._retrieval_config.min_retrieval_score

        if retrieval.gating_score < threshold or not retrieval.contexts:
            skip_reason = (
                "below_retrieval_threshold"
                if retrieval.gating_score < threshold
                else "no_active_sections"
            )
            await self._record_triage_skip(
                chat_id=chat_id,
                thread_id=thread_id,
                trigger_message_id=trigger_message_id,
                question_text=question_text,
                scores={
                    **retrieval.scores_dict(),
                    "gating_score": retrieval.gating_score,
                    "threshold": threshold,
                    "stage": "retrieval_first",
                    "reason": skip_reason,
                },
                model_usage=retrieval.planning_usage_dict(),
                started_ns=started_ns,
                existing_question_id=existing_question_id,
                reason=skip_reason,
            )
            return None

        # Stage 2: Cheap TRIAGE_MODEL structured classification
        triage_messages = build_triage_messages(
            question_text,
            recent_messages,
            retrieval.contexts,
            max_history_message_chars=self._retrieval_config.history_message_max_chars,
        )
        triage_llm_result = await self._llm.generate_structured_with_usage(
            "triage",
            triage_messages,
            TriageResult,
        )
        triage = triage_llm_result.value

        should_queue = (
            triage.is_question
            and triage.needs_kb
            and not triage.is_addressed_to_human_only
            and triage.confidence >= self._config.triage_min_confidence
        )
        if not should_queue:
            await self._record_triage_skip(
                chat_id=chat_id,
                thread_id=thread_id,
                trigger_message_id=trigger_message_id,
                question_text=question_text,
                scores={
                    **retrieval.scores_dict(),
                    "gating_score": retrieval.gating_score,
                    "triage_confidence": triage.confidence,
                    "is_question": triage.is_question,
                    "needs_kb": triage.needs_kb,
                    "is_addressed_to_human_only": triage.is_addressed_to_human_only,
                    "stage": "triage_llm",
                    "reason": triage.reason,
                },
                model_usage={
                    **retrieval.planning_usage_dict(),
                    **_usage_to_dict(triage_usage=triage_llm_result.usage),
                },
                started_ns=started_ns,
                existing_question_id=existing_question_id,
                reason=triage.reason or "triage_rejected",
            )
            return None

        now = self._clock()
        due_at = now + timedelta(seconds=self._config.passive_delay_seconds)
        expires_at = now + timedelta(seconds=self._question_ttl_seconds)
        section_ids = [ctx.section_id for ctx in retrieval.contexts]

        if existing_question_id is not None:
            await self._repository.transition_debouncing_to_waiting(
                question_id=existing_question_id,
                top_retrieval_score=retrieval.gating_score,
                retrieved_section_ids=section_ids,
                triage_confidence=triage.confidence,
                triage_reason=triage.reason,
                due_at=due_at,
                expires_at=expires_at,
            )
            return PendingQuestion(
                id=existing_question_id,
                chat_id=chat_id,
                thread_id=thread_id,
                trigger_message_id=trigger_message_id,
                merged_message_ids=list(merged_message_ids),
                user_id=user_id,
                question_text=question_text,
                status=PendingQuestionStatus.WAITING_HUMAN,
                top_retrieval_score=retrieval.gating_score,
                retrieved_section_ids=section_ids,
                triage_confidence=triage.confidence,
                triage_reason=triage.reason,
                debounce_until=debounce_until,
                due_at=due_at,
                expires_at=expires_at,
                snooze_count=0,
            )

        return await self._repository.create_pending_question(
            chat_id=chat_id,
            thread_id=thread_id,
            trigger_message_id=trigger_message_id,
            merged_message_ids=merged_message_ids,
            user_id=user_id,
            question_text=question_text,
            status=PendingQuestionStatus.WAITING_HUMAN,
            top_retrieval_score=retrieval.gating_score,
            retrieved_section_ids=section_ids,
            triage_confidence=triage.confidence,
            triage_reason=triage.reason,
            debounce_until=debounce_until,
            due_at=due_at,
            expires_at=expires_at,
            snooze_count=0,
            created_at=now,
        )

    async def _record_triage_skip(
        self,
        *,
        chat_id: int,
        thread_id: int,
        trigger_message_id: int,
        question_text: str,
        scores: dict[str, Any],
        model_usage: dict[str, Any],
        started_ns: int,
        existing_question_id: int | None,
        reason: str,
    ) -> None:
        if existing_question_id is not None:
            await self._repository.mark_pending_question_status(
                question_id=existing_question_id,
                status=PendingQuestionStatus.SKIPPED,
                triage_reason=reason,
            )
        latency_ms = int((time.monotonic_ns() - started_ns) / 1_000_000)
        await self._repository.insert_audit_log(
            AuditLogEntry(
                event_type=AuditEventType.TRIAGE_SKIP,
                chat_id=chat_id,
                thread_id=thread_id,
                trigger_message_id=trigger_message_id,
                question_text=question_text,
                scores=scores,
                model_usage=model_usage,
                latency_ms=latency_ms,
            )
        )

    # ------------------------------------------------------------------
    # Stages 3, 4, 5: Poller tick, Judge, Throttle, Answer & Dispatch
    # ------------------------------------------------------------------

    async def poll_once(self) -> int:
        """Execute one deterministic watcher polling iteration."""
        await self._repository.expire_overdue_questions(
            ttl_seconds=self._question_ttl_seconds,
        )

        # Crash-recovery / DB-backed debounce rows, if any exist
        due_debouncing = await self._repository.fetch_due_debouncing_questions(
            limit=self._config.watcher_batch_size
        )
        for pending in due_debouncing:
            if not await self._check_pending_binding(pending):
                continue
            passed, reason = passes_stage0_filter(
                pending.question_text,
                min_chars=self._min_message_chars,
            )
            if not passed:
                await self._repository.mark_pending_question_status(
                    question_id=pending.id,
                    status=PendingQuestionStatus.SKIPPED,
                    triage_reason=reason,
                )
                continue
            try:
                await self._evaluate_and_enqueue(
                    chat_id=pending.chat_id,
                    thread_id=pending.thread_id,
                    user_id=pending.user_id,
                    trigger_message_id=pending.trigger_message_id,
                    merged_message_ids=pending.merged_message_ids,
                    question_text=pending.question_text,
                    debounce_until=pending.debounce_until,
                    existing_question_id=pending.id,
                )
            except Exception:
                logger.exception(
                    "Failed to triage DB debouncing question",
                    extra={"question_id": pending.id, "chat_id": pending.chat_id},
                )

        claimed = await self._repository.claim_due_waiting_questions(
            limit=self._config.watcher_batch_size
        )
        processed = 0
        for item in claimed:
            processed += 1
            try:
                await self._process_due_question(item.question, item.created_at)
            except Exception as exc:
                logger.exception(
                    "Unhandled error while processing due pending_question",
                    extra={
                        "question_id": item.question.id,
                        "chat_id": item.question.chat_id,
                        "trigger_message_id": item.question.trigger_message_id,
                    },
                )
                with contextlib.suppress(Exception):
                    await self._repository.insert_audit_log(
                        AuditLogEntry(
                            event_type=AuditEventType.ERROR,
                            chat_id=item.question.chat_id,
                            thread_id=item.question.thread_id,
                            trigger_message_id=item.question.trigger_message_id,
                            question_text=item.question.question_text,
                            scores={"error": str(exc)},
                        )
                    )

        await self._maybe_prune_chat_history()
        return processed

    async def _maybe_prune_chat_history(self) -> None:
        now = self._clock()
        if (
            self._last_prune_at is not None
            and (now - self._last_prune_at).total_seconds()
            < self._config.history_prune_interval_seconds
        ):
            return
        self._last_prune_at = now
        try:
            pruned = await self._repository.prune_old_chat_messages(
                retention_hours=self._config.chat_history_retention_hours,
            )
            if pruned > 0:
                logger.info("Pruned old chat_messages rows", extra={"pruned_count": pruned})
        except Exception:
            logger.exception("Failed to prune old chat_messages rows")

    def _resolve_expires_at(
        self,
        question: PendingQuestion,
        created_at: datetime,
    ) -> datetime:
        if question.expires_at is not None:
            return question.expires_at
        return created_at + timedelta(seconds=self._question_ttl_seconds)

    def _can_snooze(
        self,
        *,
        question: PendingQuestion,
        created_at: datetime,
        now: datetime,
        judge: JudgeResult,
        subsequent_messages: Sequence[ChatMessageRecord],
    ) -> bool:
        if self._max_snoozes <= 0 or self._snooze_seconds <= 0:
            return False
        if question.snooze_count >= self._max_snoozes:
            return False

        expires_at = self._resolve_expires_at(question, created_at)
        if now + timedelta(seconds=self._snooze_seconds) >= expires_at:
            return False

        if judge.actively_discussed:
            return True

        if self._active_discussion_window_seconds <= 0:
            return False

        recent_cutoff = now - timedelta(seconds=self._active_discussion_window_seconds)
        return any(
            not msg.is_bot and msg.created_at >= recent_cutoff for msg in subsequent_messages
        )

    async def _check_pending_binding(self, question: PendingQuestion) -> bool:
        if (
            question.kb_id == self.kb_id
            and self._config.resolve_kb(question.chat_id, question.thread_id) == self.kb_id
        ):
            return True
        await self._repository.mark_pending_question_status(
            question_id=question.id,
            status=PendingQuestionStatus.SKIPPED,
            triage_reason="kb_binding_changed",
        )
        return False

    async def _process_due_question(
        self,
        question: PendingQuestion,
        created_at: datetime,
    ) -> None:
        if not await self._check_pending_binding(question):
            return
        started_ns = time.monotonic_ns()
        now = self._clock()

        # Check TTL expiry
        expires_at = self._resolve_expires_at(question, created_at)
        if now >= expires_at:
            await self._repository.mark_pending_question_status(
                question_id=question.id,
                status=PendingQuestionStatus.EXPIRED,
                triage_reason="ttl_expired",
            )
            return

        # Stage 3: Dual passive throttle check
        throttle_decision = await self._throttler.check_passive(
            chat_id=question.chat_id,
            thread_id=question.thread_id,
            user_id=question.user_id,
        )
        if not throttle_decision.allowed:
            await self._repository.mark_pending_question_status(
                question_id=question.id,
                status=PendingQuestionStatus.SKIPPED,
                triage_reason=f"throttled:{throttle_decision.reason}",
            )
            await self._repository.insert_audit_log(
                AuditLogEntry(
                    event_type=AuditEventType.THROTTLED,
                    chat_id=question.chat_id,
                    thread_id=question.thread_id,
                    trigger_message_id=question.trigger_message_id,
                    question_text=question.question_text,
                    scores={
                        "reason": throttle_decision.reason,
                        "scope_key": throttle_decision.scope_key,
                        "retry_after_seconds": throttle_decision.retry_after_seconds,
                    },
                    latency_ms=int((time.monotonic_ns() - started_ns) / 1_000_000),
                )
            )
            return

        # Stage 4: Load messages posted after the question and run Judge LLM if any exist
        raw_after = await self._repository.fetch_messages_after(
            chat_id=question.chat_id,
            thread_id=question.thread_id,
            after_message_id=question.trigger_message_id,
            limit=self._config.judge_max_messages,
        )
        merged_id_set = set(question.merged_message_ids)
        subsequent_messages = [msg for msg in raw_after if msg.message_id not in merged_id_set]

        judge_reason = "no_subsequent_messages"
        judge_usage: LLMUsage | None = None

        if subsequent_messages:
            judge_messages = build_judge_messages(
                question.question_text,
                trigger_message_id=question.trigger_message_id,
                subsequent_messages=subsequent_messages,
                max_history_message_chars=self._retrieval_config.history_message_max_chars,
            )
            judge_llm_result = await self._llm.generate_structured_with_usage(
                "triage",
                judge_messages,
                JudgeResult,
            )
            judge = judge_llm_result.value
            judge_usage = judge_llm_result.usage
            judge_reason = judge.reason or (
                "already_answered" if judge.already_answered else "not_needed"
            )

            if judge.already_answered or not judge.answer_still_needed:
                await self._repository.mark_pending_question_status(
                    question_id=question.id,
                    status=PendingQuestionStatus.RESOLVED_BY_HUMAN,
                    triage_reason=judge_reason,
                )
                await self._repository.insert_audit_log(
                    AuditLogEntry(
                        event_type=AuditEventType.JUDGE_SKIP,
                        chat_id=question.chat_id,
                        thread_id=question.thread_id,
                        trigger_message_id=question.trigger_message_id,
                        question_text=question.question_text,
                        scores={
                            "already_answered": judge.already_answered,
                            "answer_still_needed": judge.answer_still_needed,
                            "actively_discussed": judge.actively_discussed,
                            "human_resolver_message_id": judge.human_resolver_message_id,
                            "reason": judge.reason,
                        },
                        model_usage=_usage_to_dict(judge_usage=judge_usage),
                        latency_ms=int((time.monotonic_ns() - started_ns) / 1_000_000),
                    )
                )
                return

            # DB-persisted snooze if colleagues are actively discussing the question
            if self._can_snooze(
                question=question,
                created_at=created_at,
                now=now,
                judge=judge,
                subsequent_messages=subsequent_messages,
            ):
                new_due_at = now + timedelta(seconds=self._snooze_seconds)
                await self._repository.snooze_pending_question(
                    question_id=question.id,
                    new_due_at=new_due_at,
                    reason=f"snoozed: {judge_reason}",
                )
                logger.info(
                    "Snoozed pending question due to active human discussion",
                    extra={
                        "question_id": question.id,
                        "chat_id": question.chat_id,
                        "snooze_count": question.snooze_count + 1,
                        "actively_discussed": judge.actively_discussed,
                        "new_due_at": new_due_at.isoformat(),
                    },
                )
                return

        # Stage 5: Re-fetch active parent sections & generate grounded answer
        unique_saved_ids = list(dict.fromkeys(question.retrieved_section_ids))
        contexts = await self._rag.fetch_contexts_by_section_ids(
            unique_saved_ids,
            default_score=question.top_retrieval_score or 0.0,
        )
        retrieval_meta = RetrievalResult(
            contexts=contexts,
            top_dense_score=question.top_retrieval_score or 0.0,
            gating_score=question.top_retrieval_score or 0.0,
        )

        # If ANY saved section became stale/deleted during the 5-min wait, re-retrieve fresh docs.
        if not contexts or len(contexts) < len(unique_saved_ids):
            fresh_retrieval = await self._rag.retrieve(question.question_text)
            if (
                fresh_retrieval.gating_score < self._retrieval_config.min_retrieval_score
                or not fresh_retrieval.contexts
            ):
                await self._repository.mark_pending_question_status(
                    question_id=question.id,
                    status=PendingQuestionStatus.SKIPPED,
                    triage_reason="sections_no_longer_active",
                )
                await self._repository.insert_audit_log(
                    AuditLogEntry(
                        event_type=AuditEventType.TRIAGE_SKIP,
                        chat_id=question.chat_id,
                        thread_id=question.thread_id,
                        trigger_message_id=question.trigger_message_id,
                        question_text=question.question_text,
                        scores={
                            **fresh_retrieval.scores_dict(),
                            "reason": "sections_no_longer_active",
                        },
                        model_usage=_usage_to_dict(judge_usage=judge_usage),
                        latency_ms=int((time.monotonic_ns() - started_ns) / 1_000_000),
                    )
                )
                return
            contexts = fresh_retrieval.contexts
            retrieval_meta = fresh_retrieval

        recent_context = await self._repository.fetch_recent_messages(
            chat_id=question.chat_id,
            thread_id=question.thread_id,
            limit=self._config.max_context_messages,
        )
        rag_answer = await self._rag.generate_answer(
            question.question_text,
            contexts,
            retrieval=retrieval_meta,
            recent_messages=recent_context,
            mode="passive",
        )
        html_chunks = format_rag_answer(
            rag_answer.answer_markdown,
            rag_answer.citations,
            max_chars=self._config.max_answer_chars,
        )
        full_html = "\n\n".join(html_chunks)
        cited_doc_ids = list(dict.fromkeys(c.doc_id for c in rag_answer.citations))
        cited_section_ids = [c.section_id for c in rag_answer.citations]
        latency_ms = int((time.monotonic_ns() - started_ns) / 1_000_000)
        combined_usage = _usage_to_dict(judge_usage=judge_usage, answer_usage=rag_answer.usage)

        if self._config.shadow_mode:
            await self._shadow_handler.handle(
                ShadowReport(
                    chat_id=question.chat_id,
                    thread_id=question.thread_id,
                    trigger_message_id=question.trigger_message_id,
                    question_text=question.question_text,
                    answer_html=full_html,
                    cited_doc_ids=cited_doc_ids,
                    cited_section_ids=cited_section_ids,
                    scores=retrieval_meta.scores_dict(),
                    model_usage=combined_usage,
                    triage_reason=question.triage_reason,
                    judge_reason=judge_reason,
                    latency_ms=latency_ms,
                    is_fast_path=False,
                ),
                pending_question_id=question.id,
            )
            await self._throttler.record_passive(
                chat_id=question.chat_id,
                thread_id=question.thread_id,
                user_id=question.user_id,
            )
            return

        send_result = await self._reply_sender.send_reply(
            chat_id=question.chat_id,
            thread_id=question.thread_id,
            reply_to_message_id=question.trigger_message_id,
            html_chunks=html_chunks,
        )

        if send_result.target_deleted:
            await self._repository.mark_pending_question_status(
                question_id=question.id,
                status=PendingQuestionStatus.DELETED,
                triage_reason="target_message_deleted",
            )
            await self._repository.mark_chat_message_deleted(
                chat_id=question.chat_id,
                message_id=question.trigger_message_id,
            )
            await self._repository.insert_audit_log(
                AuditLogEntry(
                    event_type=AuditEventType.DELETED_BEFORE_REPLY,
                    chat_id=question.chat_id,
                    thread_id=question.thread_id,
                    trigger_message_id=question.trigger_message_id,
                    question_text=question.question_text,
                    answer_html=full_html,
                    cited_doc_ids=cited_doc_ids,
                    cited_section_ids=cited_section_ids,
                    scores=retrieval_meta.scores_dict(),
                    model_usage=combined_usage,
                    latency_ms=latency_ms,
                )
            )
            return

        if not send_result.sent:
            await self._repository.mark_pending_question_status(
                question_id=question.id,
                status=PendingQuestionStatus.SKIPPED,
                triage_reason=f"send_failed:{send_result.error or 'unknown'}",
            )
            await self._repository.insert_audit_log(
                AuditLogEntry(
                    event_type=AuditEventType.ERROR,
                    chat_id=question.chat_id,
                    thread_id=question.thread_id,
                    trigger_message_id=question.trigger_message_id,
                    question_text=question.question_text,
                    scores={"error": send_result.error or "send_failed"},
                    model_usage=combined_usage,
                    latency_ms=latency_ms,
                )
            )
            return

        await self._repository.mark_pending_question_status(
            question_id=question.id,
            status=PendingQuestionStatus.ANSWERED,
            bot_reply_message_id=send_result.first_message_id,
            triage_reason=judge_reason,
        )
        await self._throttler.record_passive(
            chat_id=question.chat_id,
            thread_id=question.thread_id,
            user_id=question.user_id,
        )
        if send_result.first_message_id is not None:
            await self._repository.save_chat_message(
                chat_id=question.chat_id,
                thread_id=question.thread_id,
                message_id=send_result.first_message_id,
                reply_to_message_id=question.trigger_message_id,
                user_id=None,
                username="bot",
                is_bot=True,
                text=rag_answer.answer_markdown,
            )

        await self._repository.insert_audit_log(
            AuditLogEntry(
                event_type=AuditEventType.PASSIVE_ANSWER,
                chat_id=question.chat_id,
                thread_id=question.thread_id,
                trigger_message_id=question.trigger_message_id,
                question_text=question.question_text,
                answer_html=full_html,
                cited_doc_ids=cited_doc_ids,
                cited_section_ids=cited_section_ids,
                scores=retrieval_meta.scores_dict(),
                model_usage=combined_usage,
                latency_ms=latency_ms,
            )
        )

    async def run_forever(self, stop_event: asyncio.Event) -> None:
        """Run background polling loop until `stop_event` is set."""
        logger.info(
            "Passive watcher background loop started",
            extra={
                "poll_seconds": self._config.watcher_poll_seconds,
                "passive_delay_seconds": self._config.passive_delay_seconds,
                "shadow_mode": self._config.shadow_mode,
            },
        )
        while not stop_event.is_set():
            try:
                await self.poll_once()
            except Exception:
                logger.exception("Passive watcher poll iteration failed")

            try:
                await asyncio.wait_for(
                    stop_event.wait(),
                    timeout=self._config.watcher_poll_seconds,
                )
            except TimeoutError:
                continue

        logger.info("Passive watcher background loop stopped")
