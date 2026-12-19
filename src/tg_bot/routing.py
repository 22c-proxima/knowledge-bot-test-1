"""Fail-closed chat/topic routing for one polling bot with multiple isolated KBs."""

from __future__ import annotations

from collections.abc import Mapping
from html import escape

from aiogram.types import Message

from shared.config import KnowledgeBaseConfig, TelegramConfig
from tg_bot.handlers import BotHandlers, TelegramReplySender, is_fast_path_trigger


class KnowledgeBaseRouter:
    """Route before reading history, enqueueing work, or invoking any model."""

    def __init__(
        self,
        *,
        config: TelegramConfig,
        knowledge_bases: list[KnowledgeBaseConfig],
        handlers: Mapping[str, BotHandlers],
        reply_sender: TelegramReplySender,
        bot_id: int,
        bot_username: str | None,
    ) -> None:
        self._config = config
        self._titles = {kb.id: kb.title for kb in knowledge_bases}
        self._handlers = dict(handlers)
        self._reply_sender = reply_sender
        self._bot_id = bot_id
        self._bot_username = bot_username

    def _is_kb_command(self, message: Message) -> bool:
        command = (message.text or "").split(maxsplit=1)[0].lower() if message.text else ""
        if command == "/kb":
            return True
        return bool(self._bot_username and command == f"/kb@{self._bot_username.lower()}")

    async def _route(self, message: Message, *, edited: bool) -> None:
        chat_id, thread_id = message.chat.id, message.message_thread_id or 0
        if chat_id not in self._config.allowed_chat_ids:
            return
        kb_id = self._config.resolve_kb(chat_id, thread_id)
        if self._is_kb_command(message):
            if edited:
                return
            if kb_id in self._handlers:
                text = (
                    f"База знаний: <b>{escape(self._titles[kb_id])}</b> "
                    f"(<code>{escape(kb_id)}</code>)."
                )
            else:
                text = "Для этой темы база знаний не назначена. Поиск отключён."
            await self._notice(
                message,
                f"{text}\nChat ID: <code>{chat_id}</code>\nThread ID: <code>{thread_id}</code>",
            )
            return
        handler = self._handlers.get(kb_id) if kb_id is not None else None
        if handler is None:
            if not edited and is_fast_path_trigger(
                message, bot_id=self._bot_id, bot_username=self._bot_username
            ):
                await self._notice(
                    message,
                    "Для этой темы база знаний не назначена. Обратитесь к администратору; "
                    "поиск по другим базам отключён.",
                )
            return
        if edited:
            await handler.handle_edited_message(message)
        else:
            await handler.handle_message(message)

    async def _notice(self, message: Message, text: str) -> None:
        await self._reply_sender.send_reply(
            chat_id=message.chat.id,
            thread_id=message.message_thread_id or 0,
            reply_to_message_id=message.message_id,
            html_chunks=[text],
        )

    async def handle_message(self, message: Message) -> None:
        await self._route(message, edited=False)

    async def handle_edited_message(self, message: Message) -> None:
        await self._route(message, edited=True)
