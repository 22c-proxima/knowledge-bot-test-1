"""Shadow Mode handler: append-only audit logging and optional admin-chat diagnostics."""

from __future__ import annotations

from typing import Any, Protocol
from uuid import UUID

from aiogram.enums import ParseMode
from aiogram.types import LinkPreviewOptions
from pydantic import BaseModel, ConfigDict, Field

from shared.contracts import AuditEventType, PendingQuestionStatus
from shared.logging import get_logger
from tg_bot.formatter import escape_html, split_telegram_html
from tg_bot.repository import AuditLogEntry

logger = get_logger(__name__)

_QUESTION_PREVIEW_MAX_CHARS = 400


class ShadowAuditStore(Protocol):
    """Minimal repository surface required by `ShadowModeHandler`."""

    async def insert_audit_log(self, entry: AuditLogEntry) -> int: ...

    async def mark_pending_question_status(
        self,
        *,
        question_id: int,
        status: PendingQuestionStatus,
        bot_reply_message_id: int | None = None,
        triage_reason: str | None = None,
    ) -> bool: ...


class ShadowMessageSender(Protocol):
    """Minimal Telegram sender surface compatible with `aiogram.Bot`."""

    async def send_message(
        self,
        chat_id: int,
        text: str,
        *,
        parse_mode: str | None = ...,
        link_preview_options: LinkPreviewOptions | None = ...,
    ) -> Any: ...


class ShadowReport(BaseModel):
    """Structured shadow-mode decision payload and drafted HTML reply."""

    model_config = ConfigDict(frozen=True)

    chat_id: int
    thread_id: int = 0
    trigger_message_id: int
    question_text: str
    answer_html: str
    cited_doc_ids: list[str] = Field(default_factory=list)
    cited_section_ids: list[UUID] = Field(default_factory=list)
    scores: dict[str, Any] = Field(default_factory=dict)
    model_usage: dict[str, Any] = Field(default_factory=dict)
    triage_reason: str | None = None
    judge_reason: str | None = None
    latency_ms: int | None = None
    is_fast_path: bool = False


class ShadowModeHandler:
    """Routes prospective replies to `audit_log` and an optional shadow/admin chat."""

    def __init__(
        self,
        *,
        repository: ShadowAuditStore,
        bot: ShadowMessageSender | None = None,
        shadow_chat_id: int | None = None,
        max_message_chars: int = 3500,
    ) -> None:
        self._repository = repository
        self._bot = bot
        self._shadow_chat_id = shadow_chat_id
        self._max_message_chars = max_message_chars

    @property
    def shadow_chat_id(self) -> int | None:
        return self._shadow_chat_id

    def format_diagnostic_summary(self, report: ShadowReport) -> list[str]:
        """Build safe Telegram HTML diagnostic chunks for the admin/shadow chat."""
        path_label = "fast_path" if report.is_fast_path else "passive_watcher"
        dense_score = report.scores.get("dense")
        rrf_score = report.scores.get("rrf")
        reranker_score = report.scores.get("reranker")

        score_parts: list[str] = []
        if isinstance(dense_score, int | float) and not isinstance(dense_score, bool):
            score_parts.append(f"dense={dense_score:.3f}")
        if isinstance(rrf_score, int | float) and not isinstance(rrf_score, bool):
            score_parts.append(f"rrf={rrf_score:.4f}")
        if isinstance(reranker_score, int | float) and not isinstance(reranker_score, bool):
            score_parts.append(f"reranker={reranker_score:.3f}")
        score_line = ", ".join(score_parts) if score_parts else "n/a"

        q_preview = report.question_text.strip()
        if len(q_preview) > _QUESTION_PREVIEW_MAX_CHARS:
            q_preview = f"{q_preview[:_QUESTION_PREVIEW_MAX_CHARS]}…"

        header_lines: list[str] = [
            f"<b>[Shadow Mode | {escape_html(path_label)}]</b>",
            (
                f"<b>Chat:</b> <code>{report.chat_id}</code> | "
                f"<b>Thread:</b> <code>{report.thread_id}</code> | "
                f"<b>Msg:</b> <code>{report.trigger_message_id}</code>"
            ),
            f"<b>Scores:</b> <code>{escape_html(score_line)}</code>",
        ]
        if report.triage_reason:
            header_lines.append(f"<b>Triage:</b> {escape_html(report.triage_reason)}")
        if report.judge_reason:
            header_lines.append(f"<b>Judge:</b> {escape_html(report.judge_reason)}")

        header_lines.append(f"<b>Вопрос:</b> {escape_html(q_preview)}")
        header_lines.append("<b>Черновик ответа:</b>")

        combined = "\n".join(header_lines) + "\n\n" + report.answer_html
        return split_telegram_html(combined, max_len=self._max_message_chars)

    async def handle(
        self,
        report: ShadowReport,
        *,
        pending_question_id: int | None = None,
    ) -> int:
        """Persist shadow answer to `audit_log`, update pending row, and notify shadow chat."""
        enriched_scores: dict[str, Any] = dict(report.scores)
        if report.triage_reason:
            enriched_scores["triage_reason"] = report.triage_reason
        if report.judge_reason:
            enriched_scores["judge_reason"] = report.judge_reason
        enriched_scores["path"] = "fast_path" if report.is_fast_path else "passive_watcher"

        audit_id = await self._repository.insert_audit_log(
            AuditLogEntry(
                event_type=AuditEventType.SHADOW_ANSWER,
                chat_id=report.chat_id,
                thread_id=report.thread_id,
                trigger_message_id=report.trigger_message_id,
                question_text=report.question_text,
                answer_html=report.answer_html,
                cited_doc_ids=list(report.cited_doc_ids),
                cited_section_ids=list(report.cited_section_ids),
                scores=enriched_scores,
                model_usage=dict(report.model_usage),
                latency_ms=report.latency_ms,
            )
        )

        if pending_question_id is not None:
            await self._repository.mark_pending_question_status(
                question_id=pending_question_id,
                status=PendingQuestionStatus.SHADOW_LOGGED,
                triage_reason=report.judge_reason or report.triage_reason,
            )

        if self._shadow_chat_id is not None and self._bot is not None:
            chunks = self.format_diagnostic_summary(report)
            for chunk in chunks:
                try:
                    await self._bot.send_message(
                        chat_id=self._shadow_chat_id,
                        text=chunk,
                        parse_mode=ParseMode.HTML,
                        link_preview_options=LinkPreviewOptions(is_disabled=True),
                    )
                except Exception:
                    logger.warning(
                        "Failed to deliver Shadow Mode diagnostic message to shadow_chat_id",
                        extra={
                            "shadow_chat_id": self._shadow_chat_id,
                            "source_chat_id": report.chat_id,
                            "trigger_message_id": report.trigger_message_id,
                        },
                        exc_info=True,
                    )
                    break

        return audit_id
