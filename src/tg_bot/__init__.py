"""Knowledge-Bot Telegram Bot & 5-Minute Passive Watcher service package."""

from tg_bot.debouncer import DebouncedBatch, MessageDebouncer
from tg_bot.formatter import (
    escape_html,
    format_rag_answer,
    format_sources_block,
    markdown_to_telegram_html,
    split_telegram_html,
)
from tg_bot.handlers import BotHandlers, TelegramReplySender, build_router
from tg_bot.rag import Citation, RAGAnswer, RAGPipeline, RetrievalResult
from tg_bot.repository import (
    AuditLogEntry,
    BotRepository,
    ChatMessageRecord,
    ClaimedPendingQuestion,
    ParentSectionRecord,
    ThrottleRecord,
)
from tg_bot.shadow import ShadowModeHandler, ShadowReport
from tg_bot.throttler import ThrottleDecision, Throttler
from tg_bot.watcher import PassiveWatcher, ReplySender, ReplySendResult, passes_stage0_filter

__all__ = [
    "AuditLogEntry",
    "BotHandlers",
    "BotRepository",
    "ChatMessageRecord",
    "Citation",
    "ClaimedPendingQuestion",
    "DebouncedBatch",
    "MessageDebouncer",
    "ParentSectionRecord",
    "PassiveWatcher",
    "RAGAnswer",
    "RAGPipeline",
    "ReplySendResult",
    "ReplySender",
    "RetrievalResult",
    "ShadowModeHandler",
    "ShadowReport",
    "TelegramReplySender",
    "ThrottleDecision",
    "ThrottleRecord",
    "Throttler",
    "build_router",
    "escape_html",
    "format_rag_answer",
    "format_sources_block",
    "markdown_to_telegram_html",
    "passes_stage0_filter",
    "split_telegram_html",
]
