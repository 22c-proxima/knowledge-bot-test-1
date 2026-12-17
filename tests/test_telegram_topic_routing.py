"""Forum root replies must stay passive; genuine replies to the bot stay direct."""

import unittest
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

from aiogram.enums import ChatType, MessageEntityType
from aiogram.types import Chat, ForumTopicCreated, Message, MessageEntity, User

from shared.config import TelegramConfig
from tg_bot.handlers import BotHandlers, is_fast_path_trigger

BOT_ID = 12345
BOT_USERNAME = "test_knowledge_bot"
CHAT_ID = -1001234567890
NOW = datetime(2026, 12, 17, tzinfo=UTC)
BOT = User(id=BOT_ID, is_bot=True, first_name="Test bot", username=BOT_USERNAME)
HUMAN = User(id=54321, is_bot=False, first_name="Tester")
FORUM = Chat(id=CHAT_ID, type=ChatType.SUPERGROUP, is_forum=True)


def reply(message_id=60, *, author=BOT, service=False):
    return Message(
        message_id=message_id,
        date=NOW,
        chat=FORUM,
        from_user=author,
        text=None if service else "Сообщение",
        forum_topic_created=ForumTopicCreated(name="Астрономия", icon_color=7322096)
        if service
        else None,
    )


def incoming(*, reply_to=None, thread=60, text="Марс больше Земли!", **kwargs):
    return Message(
        message_id=100,
        date=NOW,
        chat=FORUM,
        from_user=HUMAN,
        message_thread_id=thread,
        reply_to_message=reply_to,
        text=text,
        **kwargs,
    )


def direct(message):
    return is_fast_path_trigger(message, bot_id=BOT_ID, bot_username=BOT_USERNAME)


class FastPathTriggerTests(unittest.TestCase):
    def test_bot_authored_topic_root_is_passive(self):
        self.assertFalse(direct(incoming(reply_to=reply(service=True), is_topic_message=True)))

    def test_root_detected_by_id_even_without_service_payload(self):
        self.assertFalse(direct(incoming(reply_to=reply())))

    def test_topic_creation_service_without_thread_id_is_passive(self):
        self.assertFalse(direct(incoming(reply_to=reply(service=True), thread=None)))

    def test_real_reply_to_bot_in_topic_is_direct(self):
        self.assertTrue(direct(incoming(reply_to=reply(69), is_topic_message=True)))

    def test_reply_to_human_is_passive(self):
        self.assertFalse(direct(incoming(reply_to=reply(69, author=HUMAN))))

    def test_plain_topic_message_is_passive(self):
        self.assertFalse(direct(incoming()))

    def test_explicit_mention_in_root_reply_is_direct(self):
        self.assertTrue(
            direct(incoming(reply_to=reply(service=True), text=f"@{BOT_USERNAME} помоги"))
        )

    def test_text_mention_in_root_reply_is_direct(self):
        message = incoming(
            reply_to=reply(service=True),
            text="Ассистент, помоги",
            entities=[
                MessageEntity(type=MessageEntityType.TEXT_MENTION, offset=0, length=9, user=BOT)
            ],
        )
        self.assertTrue(direct(message))

    def test_caption_mention_in_root_reply_is_direct(self):
        message = incoming(
            reply_to=reply(service=True), text=None, caption=f"@{BOT_USERNAME} помоги"
        )
        self.assertTrue(direct(message))

    def test_non_forum_reply_to_bot_is_direct(self):
        self.assertTrue(direct(incoming(reply_to=reply(69), thread=None)))

    def test_private_message_remains_direct(self):
        message = Message(
            message_id=100,
            date=NOW,
            chat=Chat(id=HUMAN.id, type=ChatType.PRIVATE),
            from_user=HUMAN,
            text="Привет",
        )
        self.assertTrue(direct(message))

    def test_reply_without_author_is_passive(self):
        self.assertFalse(direct(incoming(reply_to=reply(69, author=None))))


class HandlerRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.repository = MagicMock()
        self.repository.save_chat_message = AsyncMock()
        self.debouncer = MagicMock()
        self.debouncer.add_message = AsyncMock()
        self.handlers = BotHandlers(
            config=TelegramConfig(allowed_chat_ids=[CHAT_ID]),
            bot_id=BOT_ID,
            bot_username=BOT_USERNAME,
            repository=self.repository,
            rag=MagicMock(),
            throttler=MagicMock(),
            debouncer=self.debouncer,
            shadow_handler=MagicMock(),
            reply_sender=MagicMock(),
        )
        self.handlers._handle_fast_path = AsyncMock()

    async def test_root_reply_goes_to_debouncer_and_keeps_topic(self):
        await self.handlers.handle_message(incoming(reply_to=reply(service=True)))
        self.handlers._handle_fast_path.assert_not_awaited()
        self.debouncer.add_message.assert_awaited_once()
        self.assertEqual(self.debouncer.add_message.await_args.kwargs["thread_id"], 60)
        self.assertEqual(
            self.repository.save_chat_message.await_args.kwargs["reply_to_message_id"], 60
        )

    async def test_real_reply_goes_to_fast_path_and_keeps_topic(self):
        await self.handlers.handle_message(incoming(reply_to=reply(69)))
        self.handlers._handle_fast_path.assert_awaited_once()
        self.debouncer.add_message.assert_not_awaited()
        self.assertEqual(self.handlers._handle_fast_path.await_args.kwargs["thread_id"], 60)
        self.assertEqual(
            self.repository.save_chat_message.await_args.kwargs["reply_to_message_id"], 69
        )

    async def test_mention_in_root_reply_goes_to_fast_path(self):
        await self.handlers.handle_message(
            incoming(reply_to=reply(service=True), text=f"@{BOT_USERNAME} помоги")
        )
        self.handlers._handle_fast_path.assert_awaited_once()
        self.debouncer.add_message.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
