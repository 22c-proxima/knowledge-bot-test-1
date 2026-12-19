"""Russian LLM prompt builders for Triage, 5-minute Judge, and grounded RAG answers."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Literal, Protocol

from shared.config import RetrievalConfig
from shared.contracts import DocKind, RetrievedContext
from shared.llm import ChatMessage
from shared.prompts import load_prompt

AnswerMode = Literal["fast", "passive"]


class PromptChatMessage(Protocol):
    """Minimal read-only message projection used to render chat history in prompts."""

    @property
    def message_id(self) -> int: ...

    @property
    def username(self) -> str | None: ...

    @property
    def user_id(self) -> int | None: ...

    @property
    def is_bot(self) -> bool: ...

    @property
    def text(self) -> str: ...

    @property
    def created_at(self) -> datetime: ...


def _author_label(msg: PromptChatMessage) -> str:
    if msg.is_bot:
        return "bot"
    if msg.username:
        return f"@{msg.username}"
    if msg.user_id is not None:
        return f"user:{msg.user_id}"
    return "unknown"


def format_chat_history(
    messages: Sequence[PromptChatMessage],
    *,
    max_chars_per_message: int | None = None,
) -> str:
    """Format a chronological slice of topic messages for LLM prompts."""
    if not messages:
        return "(нет сообщений)"
    if max_chars_per_message is None:
        max_chars_per_message = RetrievalConfig().history_message_max_chars

    lines: list[str] = []
    for msg in messages:
        ts = msg.created_at.strftime("%H:%M:%S")
        body = msg.text.strip()
        if len(body) > max_chars_per_message:
            body = f"{body[:max_chars_per_message]}…"
        lines.append(f"[msg_id={msg.message_id} | {ts} | {_author_label(msg)}]: {body}")
    return "\n".join(lines)


def format_context_sections(contexts: Sequence[RetrievedContext]) -> str:
    """Render parent KB sections with explicit source IDs and heading paths."""
    if not contexts:
        return "(подходящие разделы базы знаний не найдены)"

    blocks: list[str] = []
    for idx, ctx in enumerate(contexts, start=1):
        heading = " › ".join(ctx.heading_path) if ctx.heading_path else "Без раздела"
        kind_label = "код" if ctx.doc_kind == DocKind.CODE else "документ"
        header = f"[S{idx}] {ctx.title} ({kind_label}) | Раздел: {heading}"
        parts = [header]
        if ctx.code_summary:
            parts.append(f"Краткое описание файла: {ctx.code_summary.strip()}")
        parts.append(ctx.content.strip())
        blocks.append("\n".join(parts))

    return "\n\n---\n\n".join(blocks)


_TRIAGE_SYSTEM_PROMPT = load_prompt("tg_bot", "triage.md")


def build_triage_messages(
    question_text: str,
    recent_messages: Sequence[PromptChatMessage],
    contexts: Sequence[RetrievedContext],
    *,
    max_history_message_chars: int | None = None,
) -> list[ChatMessage]:
    """Build messages for Stage 2 `TRIAGE_MODEL` (`TriageResult`)."""
    history = format_chat_history(recent_messages, max_chars_per_message=max_history_message_chars)
    user_content = (
        f"Недавний контекст топика:\n{history}\n\n"
        f"Оцениваемое сообщение пользователя:\n{question_text.strip()}\n\n"
        f"Найденные разделы базы знаний:\n{format_context_sections(contexts)}"
    )
    return [
        {"role": "system", "content": _TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


_JUDGE_SYSTEM_PROMPT = load_prompt("tg_bot", "judge.md")


def build_judge_messages(
    question_text: str,
    *,
    trigger_message_id: int,
    subsequent_messages: Sequence[PromptChatMessage],
    question_author: str | None = None,
    max_history_message_chars: int | None = None,
) -> list[ChatMessage]:
    """Build messages for T+5m Judge `TRIAGE_MODEL` (`JudgeResult`)."""
    history = format_chat_history(
        subsequent_messages, max_chars_per_message=max_history_message_chars
    )
    author_line = f"Автор вопроса: {question_author}\n" if question_author else ""
    user_content = (
        f"{author_line}"
        f"Исходный вопрос [msg_id={trigger_message_id}]:\n{question_text.strip()}\n\n"
        f"Сообщения в топике после вопроса:\n{history}"
    )
    return [
        {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


_ANSWER_FAST_SYSTEM_PROMPT = (
    load_prompt("tg_bot", "answer_fast.md") + "\n\n" + load_prompt("tg_bot", "answer_common.md")
)

_ANSWER_PASSIVE_SYSTEM_PROMPT = (
    load_prompt("tg_bot", "answer_passive.md") + "\n\n" + load_prompt("tg_bot", "answer_common.md")
)


def build_answer_messages(
    question_text: str,
    contexts: Sequence[RetrievedContext],
    *,
    recent_messages: Sequence[PromptChatMessage] = (),
    mode: AnswerMode = "fast",
    max_history_message_chars: int | None = None,
) -> list[ChatMessage]:
    """Build messages for strictly grounded `ANSWER_MODEL` generation."""
    history = format_chat_history(recent_messages, max_chars_per_message=max_history_message_chars)
    system_prompt = (
        _ANSWER_PASSIVE_SYSTEM_PROMPT if mode == "passive" else _ANSWER_FAST_SYSTEM_PROMPT
    )

    parts: list[str] = []
    if recent_messages:
        parts.append(f"Недавний контекст топика:\n{history}")
    parts.append(f"Вопрос пользователя:\n{question_text.strip()}")
    parts.append(f"Разделы базы знаний:\n{format_context_sections(contexts)}")

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def build_query_plan_messages(
    question_text: str,
    recent_messages: Sequence[PromptChatMessage] = (),
    *,
    max_queries: int = 4,
    max_history_message_chars: int | None = None,
) -> list[ChatMessage]:
    """Build instructions for bounded, topic-local compound-query planning."""
    history = format_chat_history(recent_messages, max_chars_per_message=max_history_message_chars)
    return [
        {"role": "system", "content": load_prompt("tg_bot", "query_plan.md")},
        {
            "role": "user",
            "content": (
                f"Максимальное число запросов: {max_queries}\n\n"
                f"Контекст топика:\n{history}\n\n"
                f"Исходный вопрос:\n{question_text.strip()}"
            ),
        },
    ]
