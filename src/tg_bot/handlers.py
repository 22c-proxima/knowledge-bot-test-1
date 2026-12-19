"""Aiogram 3.34+ message/edit handlers, Fast Path RAG, and safe threaded reply sender."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Any, Protocol
from uuid import UUID

from aiogram import Bot, Router
from aiogram.enums import ChatType, MessageEntityType, ParseMode
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.types import LinkPreviewOptions, Message, MessageEntity, ReplyParameters

from shared.config import TelegramConfig
from shared.contracts import AuditEventType
from shared.logging import get_logger
from tg_bot.debouncer import MessageDebouncer
from tg_bot.formatter import format_rag_answer
from tg_bot.rag import RAGPipeline
from tg_bot.repository import AuditLogEntry, BotRepository
from tg_bot.shadow import ShadowModeHandler, ShadowReport
from tg_bot.throttler import Throttler
from tg_bot.watcher import ReplySender, ReplySendResult

logger = get_logger(__name__)

_DELETED_REPLY_PATTERNS: tuple[str, ...] = (
    "message to be replied not found",
    "replied message not found",
    "message to reply not found",
)

_NO_KB_MATCH_HTML = "В моей базе знаний нет подходящих сведений, чтобы ответить на этот вопрос."


def is_deleted_reply_error(exc: TelegramBadRequest) -> bool:
    """Return True when Telegram rejects a reply because the target message was deleted."""
    msg = str(exc).lower()
    return any(pattern in msg for pattern in _DELETED_REPLY_PATTERNS)


def extract_message_text(message: Message) -> str:
    """Extract plain text from a Telegram message or media caption."""
    return (message.text or message.caption or "").strip()


def extract_thread_id(message: Message) -> int:
    """Normalize Telegram Forum Topic ID (`0` when outside a topic)."""
    return int(message.message_thread_id) if message.message_thread_id is not None else 0


def _entities_mention_bot(
    text: str,
    entities: Sequence[MessageEntity] | None,
    *,
    bot_id: int,
    bot_username: str | None,
) -> bool:
    if not entities:
        return False

    target_handle = f"@{bot_username.lower()}" if bot_username else None
    for entity in entities:
        if (
            entity.type == MessageEntityType.TEXT_MENTION
            and entity.user is not None
            and entity.user.id == bot_id
        ):
            return True
        if entity.type == MessageEntityType.MENTION and target_handle is not None:
            mention = text[entity.offset : entity.offset + entity.length].lower()
            if mention == target_handle:
                return True
    return False


def is_fast_path_trigger(
    message: Message,
    *,
    bot_id: int,
    bot_username: str | None,
) -> bool:
    """Return True for direct `@mention`, reply to bot's own message, or private DM."""
    if message.chat.type == ChatType.PRIVATE:
        return True

    reply_to = message.reply_to_message
    # Telegram can attach the topic-creation message as reply_to_message for an
    # ordinary post in a forum topic. Its author may be this bot; that does not
    # mean the user addressed the bot. Some updates omit the service payload,
    # so also recognize the root by its ID. Explicit mentions still work below.
    is_topic_root_reply = reply_to is not None and (
        reply_to.forum_topic_created is not None
        or (
            message.message_thread_id is not None
            and reply_to.message_id == message.message_thread_id
        )
    )
    if (
        reply_to is not None
        and reply_to.from_user is not None
        and reply_to.from_user.id == bot_id
        and not is_topic_root_reply
    ):
        return True

    raw_text = message.text or message.caption or ""
    entities = message.entities if message.text is not None else message.caption_entities
    if _entities_mention_bot(raw_text, entities, bot_id=bot_id, bot_username=bot_username):
        return True

    if bot_username:
        pattern = re.compile(rf"(?<!\w)@{re.escape(bot_username)}(?!\w)", flags=re.IGNORECASE)
        if pattern.search(raw_text):
            return True

    return False


def strip_bot_mention(text: str, bot_username: str | None) -> str:
    """Remove `@bot_username` mentions so retrieval queries stay semantically clean."""
    if not bot_username:
        return text.strip()
    pattern = re.compile(rf"(?<!\w)@{re.escape(bot_username)}(?!\w)", flags=re.IGNORECASE)
    cleaned = pattern.sub(" ", text)
    cleaned = re.sub(r"^\s*[,:\-–—]+\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


class TelegramReplySender:
    """Safe threaded HTML reply sender that silently aborts on deleted target messages."""

    def __init__(self, bot: Bot) -> None:
        self._bot = bot

    async def send_reply(
        self,
        *,
        chat_id: int,
        thread_id: int,
        reply_to_message_id: int,
        html_chunks: Sequence[str],
    ) -> ReplySendResult:
        """Send one or more HTML chunks strictly threaded to `reply_to_message_id`.

        CRITICAL INVARIANT: Uses `allow_sending_without_reply=False` and catches
        `TelegramBadRequest` for missing/deleted target messages, silently aborting
        instead of ever posting an unthreaded orphan message.
        """
        if not html_chunks:
            return ReplySendResult(sent=False, error="empty_chunks")

        effective_thread_id: int | None = thread_id if thread_id != 0 else None
        first_message_id: int | None = None
        current_reply_id = reply_to_message_id

        for idx, chunk in enumerate(html_chunks):
            try:
                sent_msg = await self._bot.send_message(
                    chat_id=chat_id,
                    text=chunk,
                    message_thread_id=effective_thread_id,
                    parse_mode=ParseMode.HTML,
                    link_preview_options=LinkPreviewOptions(is_disabled=True),
                    reply_parameters=ReplyParameters(
                        message_id=current_reply_id,
                        allow_sending_without_reply=False,
                    ),
                )
            except TelegramBadRequest as exc:
                if is_deleted_reply_error(exc):
                    logger.info(
                        "Silently aborting reply because target message was deleted",
                        extra={
                            "chat_id": chat_id,
                            "thread_id": thread_id,
                            "reply_to_message_id": reply_to_message_id,
                            "chunk_index": idx,
                        },
                    )
                    return ReplySendResult(
                        sent=False,
                        first_message_id=first_message_id,
                        target_deleted=True,
                        error=str(exc),
                    )
                logger.warning(
                    "TelegramBadRequest while sending reply",
                    extra={
                        "chat_id": chat_id,
                        "thread_id": thread_id,
                        "reply_to_message_id": reply_to_message_id,
                        "chunk_index": idx,
                        "error": str(exc),
                    },
                )
                return ReplySendResult(
                    sent=False,
                    first_message_id=first_message_id,
                    target_deleted=False,
                    error=str(exc),
                )
            except TelegramAPIError as exc:
                logger.warning(
                    "TelegramAPIError while sending reply",
                    extra={
                        "chat_id": chat_id,
                        "thread_id": thread_id,
                        "reply_to_message_id": reply_to_message_id,
                        "chunk_index": idx,
                        "error": str(exc),
                    },
                )
                return ReplySendResult(
                    sent=False,
                    first_message_id=first_message_id,
                    target_deleted=False,
                    error=str(exc),
                )

            if first_message_id is None:
                first_message_id = sent_msg.message_id
                current_reply_id = sent_msg.message_id

        return ReplySendResult(sent=True, first_message_id=first_message_id)


class BotHandlers:
    """Routes incoming and edited Telegram updates to Fast Path or Passive Watcher."""

    def __init__(
        self,
        *,
        config: TelegramConfig,
        bot_id: int,
        bot_username: str | None,
        repository: BotRepository,
        rag: RAGPipeline,
        throttler: Throttler,
        debouncer: MessageDebouncer,
        shadow_handler: ShadowModeHandler,
        reply_sender: ReplySender,
    ) -> None:
        self._config = config
        self._bot_id = bot_id
        self._bot_username = bot_username
        self._repository = repository
        self._rag = rag
        self._throttler = throttler
        self._debouncer = debouncer
        self._shadow_handler = shadow_handler
        self._reply_sender = reply_sender
        self._allowed_chat_ids: frozenset[int] = frozenset(config.allowed_chat_ids)

        if not self._allowed_chat_ids:
            logger.warning(
                "telegram.allowed_chat_ids is empty — bot is running in fail-closed mode "
                "and will ignore all incoming chats"
            )

    def is_chat_allowed(self, chat_id: int) -> bool:
        """Fail-closed chat allowlist check."""
        return chat_id in self._allowed_chat_ids

    async def handle_message(self, message: Message) -> None:
        """Handle a new incoming Telegram message (Fast Path vs Passive Path)."""
        user = message.from_user
        if user is None or user.is_bot:
            return

        chat_id = message.chat.id
        if not self.is_chat_allowed(chat_id):
            return

        text = extract_message_text(message)
        if not text:
            return

        thread_id = extract_thread_id(message)
        reply_to_id = (
            message.reply_to_message.message_id if message.reply_to_message is not None else None
        )

        await self._repository.save_chat_message(
            chat_id=chat_id,
            thread_id=thread_id,
            message_id=message.message_id,
            reply_to_message_id=reply_to_id,
            user_id=user.id,
            username=user.username or user.full_name,
            is_bot=False,
            text=text,
            created_at=message.date,
        )

        if is_fast_path_trigger(
            message,
            bot_id=self._bot_id,
            bot_username=self._bot_username,
        ):
            await self._handle_fast_path(
                message=message,
                chat_id=chat_id,
                thread_id=thread_id,
                user_id=user.id,
                raw_text=text,
            )
            return

        await self._debouncer.add_message(
            chat_id=chat_id,
            thread_id=thread_id,
            user_id=user.id,
            message_id=message.message_id,
            text=text,
            username=user.username or user.full_name,
        )

    async def handle_edited_message(self, message: Message) -> None:
        """Propagate `edited_message` updates into `chat_messages`, debouncer, and queue."""
        user = message.from_user
        if user is None or user.is_bot:
            return

        chat_id = message.chat.id
        if not self.is_chat_allowed(chat_id):
            return

        new_text = extract_message_text(message)
        if not new_text:
            return

        thread_id = extract_thread_id(message)
        reply_to_id = (
            message.reply_to_message.message_id if message.reply_to_message is not None else None
        )

        await self._repository.save_chat_message(
            chat_id=chat_id,
            thread_id=thread_id,
            message_id=message.message_id,
            reply_to_message_id=reply_to_id,
            user_id=user.id,
            username=user.username or user.full_name,
            is_bot=False,
            text=new_text,
            created_at=message.date,
        )

        self._debouncer.update_message(
            chat_id=chat_id,
            thread_id=thread_id,
            user_id=user.id,
            message_id=message.message_id,
            new_text=new_text,
        )

        await self._repository.update_pending_question_text(
            chat_id=chat_id,
            message_id=message.message_id,
            new_text=new_text,
        )

    async def _handle_fast_path(
        self,
        *,
        message: Message,
        chat_id: int,
        thread_id: int,
        user_id: int,
        raw_text: str,
    ) -> None:
        started_ns = time.monotonic_ns()

        decision = await self._throttler.check_fast_path(
            chat_id=chat_id,
            thread_id=thread_id,
            user_id=user_id,
        )
        if not decision.allowed:
            await self._repository.insert_audit_log(
                AuditLogEntry(
                    event_type=AuditEventType.THROTTLED,
                    chat_id=chat_id,
                    thread_id=thread_id,
                    trigger_message_id=message.message_id,
                    question_text=raw_text,
                    scores={
                        "path": "fast_path",
                        "reason": decision.reason,
                        "scope_key": decision.scope_key,
                        "retry_after_seconds": decision.retry_after_seconds,
                    },
                    latency_ms=int((time.monotonic_ns() - started_ns) / 1_000_000),
                )
            )
            return

        clean_query = strip_bot_mention(raw_text, self._bot_username)
        if not clean_query and message.reply_to_message is not None:
            clean_query = extract_message_text(message.reply_to_message)
        if not clean_query:
            return

        try:
            recent_messages = await self._repository.fetch_recent_messages(
                chat_id=chat_id,
                thread_id=thread_id,
                limit=self._config.max_context_messages,
                before_message_id=message.message_id,
            )
            retrieval = await self._rag.retrieve(clean_query, recent_messages=recent_messages)

            if not self._rag.is_relevant(retrieval):
                await self._dispatch_fast_path_reply(
                    chat_id=chat_id,
                    thread_id=thread_id,
                    user_id=user_id,
                    trigger_message_id=message.message_id,
                    question_text=clean_query,
                    html_chunks=[_NO_KB_MATCH_HTML],
                    plain_reply_text=_NO_KB_MATCH_HTML,
                    cited_doc_ids=[],
                    cited_section_ids=[],
                    scores=retrieval.scores_dict(),
                    model_usage=retrieval.planning_usage_dict(),
                    started_ns=started_ns,
                )
                return

            rag_answer = await self._rag.generate_answer(
                clean_query,
                retrieval.contexts,
                retrieval=retrieval,
                recent_messages=recent_messages,
                mode="fast",
            )
            html_chunks = format_rag_answer(
                rag_answer.answer_markdown,
                rag_answer.citations,
                max_chars=self._config.max_answer_chars,
            )
            cited_doc_ids = list(dict.fromkeys(c.doc_id for c in rag_answer.citations))
            cited_section_ids = [c.section_id for c in rag_answer.citations]
            await self._dispatch_fast_path_reply(
                chat_id=chat_id,
                thread_id=thread_id,
                user_id=user_id,
                trigger_message_id=message.message_id,
                question_text=clean_query,
                html_chunks=html_chunks,
                plain_reply_text=rag_answer.answer_markdown,
                cited_doc_ids=cited_doc_ids,
                cited_section_ids=cited_section_ids,
                scores=retrieval.scores_dict(),
                model_usage={
                    **retrieval.planning_usage_dict(),
                    "answer": rag_answer.usage.model_dump(),
                },
                started_ns=started_ns,
            )
        except Exception as exc:
            logger.exception(
                "Fast Path RAG execution failed",
                extra={
                    "chat_id": chat_id,
                    "thread_id": thread_id,
                    "message_id": message.message_id,
                },
            )
            await self._repository.insert_audit_log(
                AuditLogEntry(
                    event_type=AuditEventType.ERROR,
                    chat_id=chat_id,
                    thread_id=thread_id,
                    trigger_message_id=message.message_id,
                    question_text=clean_query,
                    scores={"path": "fast_path", "error": str(exc)},
                    latency_ms=int((time.monotonic_ns() - started_ns) / 1_000_000),
                )
            )

    async def _dispatch_fast_path_reply(
        self,
        *,
        chat_id: int,
        thread_id: int,
        user_id: int,
        trigger_message_id: int,
        question_text: str,
        html_chunks: Sequence[str],
        plain_reply_text: str,
        cited_doc_ids: list[str],
        cited_section_ids: list[UUID],
        scores: dict[str, Any],
        model_usage: dict[str, Any],
        started_ns: int,
    ) -> None:
        full_html = "\n\n".join(html_chunks)
        latency_ms = int((time.monotonic_ns() - started_ns) / 1_000_000)

        if self._config.shadow_mode and self._config.shadow_mode_affects_fast_path:
            await self._shadow_handler.handle(
                ShadowReport(
                    chat_id=chat_id,
                    thread_id=thread_id,
                    trigger_message_id=trigger_message_id,
                    question_text=question_text,
                    answer_html=full_html,
                    cited_doc_ids=cited_doc_ids,
                    cited_section_ids=cited_section_ids,
                    scores=scores,
                    model_usage=model_usage,
                    latency_ms=latency_ms,
                    is_fast_path=True,
                )
            )
            await self._throttler.record_fast_path(
                chat_id=chat_id,
                thread_id=thread_id,
                user_id=user_id,
            )
            return

        send_result = await self._reply_sender.send_reply(
            chat_id=chat_id,
            thread_id=thread_id,
            reply_to_message_id=trigger_message_id,
            html_chunks=html_chunks,
        )

        if send_result.target_deleted:
            await self._repository.mark_chat_message_deleted(
                chat_id=chat_id,
                message_id=trigger_message_id,
            )
            await self._repository.insert_audit_log(
                AuditLogEntry(
                    event_type=AuditEventType.DELETED_BEFORE_REPLY,
                    chat_id=chat_id,
                    thread_id=thread_id,
                    trigger_message_id=trigger_message_id,
                    question_text=question_text,
                    answer_html=full_html,
                    cited_doc_ids=cited_doc_ids,
                    cited_section_ids=cited_section_ids,
                    scores={**scores, "path": "fast_path"},
                    model_usage=model_usage,
                    latency_ms=latency_ms,
                )
            )
            return

        if not send_result.sent:
            await self._repository.insert_audit_log(
                AuditLogEntry(
                    event_type=AuditEventType.ERROR,
                    chat_id=chat_id,
                    thread_id=thread_id,
                    trigger_message_id=trigger_message_id,
                    question_text=question_text,
                    scores={**scores, "path": "fast_path", "error": send_result.error},
                    model_usage=model_usage,
                    latency_ms=latency_ms,
                )
            )
            return

        await self._throttler.record_fast_path(
            chat_id=chat_id,
            thread_id=thread_id,
            user_id=user_id,
        )
        if send_result.first_message_id is not None:
            await self._repository.save_chat_message(
                chat_id=chat_id,
                thread_id=thread_id,
                message_id=send_result.first_message_id,
                reply_to_message_id=trigger_message_id,
                user_id=self._bot_id,
                username=self._bot_username or "bot",
                is_bot=True,
                text=plain_reply_text,
            )

        await self._repository.insert_audit_log(
            AuditLogEntry(
                event_type=AuditEventType.FAST_PATH_ANSWER,
                chat_id=chat_id,
                thread_id=thread_id,
                trigger_message_id=trigger_message_id,
                question_text=question_text,
                answer_html=full_html,
                cited_doc_ids=cited_doc_ids,
                cited_section_ids=cited_section_ids,
                scores=scores,
                model_usage=model_usage,
                latency_ms=latency_ms,
            )
        )


class MessageHandlers(Protocol):
    async def handle_message(self, message: Message) -> None: ...
    async def handle_edited_message(self, message: Message) -> None: ...


def build_router(handlers: MessageHandlers) -> Router:
    """Create and wire an Aiogram `Router` bound to `BotHandlers`."""
    router = Router(name="tg_bot")

    @router.message()
    async def _on_message(message: Message) -> None:
        await handlers.handle_message(message)

    @router.edited_message()
    async def _on_edited_message(message: Message) -> None:
        await handlers.handle_edited_message(message)

    return router
