"""Entrypoint for the `tg-bot` service (`python -m tg_bot`)."""

from __future__ import annotations

import asyncio
import contextlib
import os

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from shared.config import LoadedConfig, load_config
from shared.db import DatabasePool, require_knowledge_bases
from shared.llm import LLMClient
from shared.logging import configure_logging, get_logger
from shared.qdrant_schema import create_qdrant_client
from tg_bot.debouncer import DebouncedBatch, MessageDebouncer
from tg_bot.handlers import BotHandlers, TelegramReplySender, build_router
from tg_bot.rag import RAGPipeline
from tg_bot.repository import BotRepository
from tg_bot.routing import KnowledgeBaseRouter
from tg_bot.shadow import ShadowModeHandler
from tg_bot.throttler import Throttler
from tg_bot.watcher import PassiveWatcher

logger = get_logger(__name__)

_WATCHER_SHUTDOWN_TIMEOUT_S = 10.0


def _resolve_shadow_chat_id(loaded: LoadedConfig) -> int | None:
    """Resolve optional admin/shadow chat ID from env settings, config.yaml, or raw env."""
    env_val: object = getattr(loaded.env, "telegram_shadow_chat_id", None)
    if isinstance(env_val, int) and not isinstance(env_val, bool):
        return env_val
    if isinstance(env_val, str) and env_val.strip():
        try:
            return int(env_val.strip())
        except ValueError:
            logger.warning(
                "Ignoring invalid telegram_shadow_chat_id setting",
                extra={"raw_value": env_val},
            )

    cfg_val: object = getattr(loaded.app.telegram, "shadow_chat_id", None)
    if isinstance(cfg_val, int) and not isinstance(cfg_val, bool):
        return cfg_val

    raw_env = os.environ.get("TELEGRAM_SHADOW_CHAT_ID", "").strip()
    if not raw_env:
        return None
    try:
        return int(raw_env)
    except ValueError:
        logger.warning(
            "Ignoring invalid TELEGRAM_SHADOW_CHAT_ID environment value",
            extra={"raw_value": raw_env},
        )
        return None


async def run_bot(loaded: LoadedConfig | None = None) -> None:
    """Initialize all read-only RAG & Telegram Bot components and run until shutdown."""
    cfg = loaded if loaded is not None else load_config()
    configure_logging(
        level=cfg.app.runtime.log_level,
        json_logs=cfg.app.runtime.json_logs,
        service="tg-bot",
    )

    postgres_dsn = cfg.resolve_postgres_dsn("bot")
    telegram_token = cfg.env.require_telegram_bot_token()
    shadow_chat_id = _resolve_shadow_chat_id(cfg)

    db_pool = DatabasePool(postgres_dsn, min_size=1, max_size=10)
    qdrant = create_qdrant_client(
        url=cfg.env.qdrant_url,
        api_key=cfg.env.get_qdrant_api_key(),
        timeout=cfg.env.qdrant_timeout_s,
    )
    llm = LLMClient(cfg.app.llm)
    bot = Bot(
        token=telegram_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )

    stop_event = asyncio.Event()
    watcher_tasks: list[asyncio.Task[None]] = []
    debouncers: list[MessageDebouncer] = []

    try:
        await db_pool.open()
        db_ok = await db_pool.healthcheck()
        if not db_ok:
            raise RuntimeError("PostgreSQL healthcheck failed during tg-bot startup")

        await require_knowledge_bases(db_pool, [kb.id for kb in cfg.app.knowledge_bases])
        me = await bot.get_me()
        reply_sender = TelegramReplySender(bot)
        handlers_by_kb: dict[str, BotHandlers] = {}
        for kb in cfg.app.knowledge_bases:
            repository = BotRepository(db_pool, kb_id=kb.id)
            rag = RAGPipeline(
                kb_id=kb.id,
                qdrant=qdrant,
                collection_name=cfg.app.llm.qdrant_collection_name(kb.id),
                llm=llm,
                repository=repository,
                retrieval_config=cfg.app.retrieval,
            )
            throttler = Throttler(repository, cfg.app.telegram.throttle)
            shadow_handler = ShadowModeHandler(
                repository=repository,
                bot=bot,
                shadow_chat_id=shadow_chat_id,
                max_message_chars=cfg.app.telegram.max_answer_chars,
            )
            watcher = PassiveWatcher(
                kb_id=kb.id,
                config=cfg.app.telegram,
                retrieval_config=cfg.app.retrieval,
                repository=repository,
                rag=rag,
                llm=llm,
                throttler=throttler,
                shadow_handler=shadow_handler,
                reply_sender=reply_sender,
            )

            async def _on_debounce_flush(
                batch: DebouncedBatch, bound_watcher: PassiveWatcher = watcher
            ) -> None:
                await bound_watcher.handle_debounced_batch(batch)

            debouncer = MessageDebouncer(
                debounce_seconds=cfg.app.telegram.debounce_seconds,
                on_flush=_on_debounce_flush,
            )
            debouncers.append(debouncer)
            handlers_by_kb[kb.id] = BotHandlers(
                config=cfg.app.telegram,
                bot_id=me.id,
                bot_username=me.username,
                repository=repository,
                rag=rag,
                throttler=throttler,
                debouncer=debouncer,
                shadow_handler=shadow_handler,
                reply_sender=reply_sender,
            )
            watcher_tasks.append(
                asyncio.create_task(watcher.run_forever(stop_event), name=f"tg-bot-watcher-{kb.id}")
            )

        routing = KnowledgeBaseRouter(
            config=cfg.app.telegram,
            knowledge_bases=cfg.app.knowledge_bases,
            handlers=handlers_by_kb,
            reply_sender=reply_sender,
            bot_id=me.id,
            bot_username=me.username,
        )
        dispatcher = Dispatcher()
        dispatcher.include_router(build_router(routing))
        logger.info(
            "Starting one polling bot with isolated knowledge bases",
            extra={
                "knowledge_base_count": len(handlers_by_kb),
                "shadow_mode": cfg.app.telegram.shadow_mode,
                "bindings_count": len(cfg.app.telegram.bindings),
            },
        )

        await dispatcher.start_polling(
            bot,
            allowed_updates=["message", "edited_message"],
        )
    finally:
        logger.info("Shutting down tg-bot service")
        stop_event.set()

        for task in watcher_tasks:
            try:
                await asyncio.wait_for(task, timeout=_WATCHER_SHUTDOWN_TIMEOUT_S)
            except TimeoutError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            except asyncio.CancelledError:
                pass

        for debouncer in debouncers:
            await debouncer.close(flush=False)

        with contextlib.suppress(Exception):
            await bot.session.close()
        with contextlib.suppress(Exception):
            await llm.aclose()
        with contextlib.suppress(Exception):
            await qdrant.close()
        with contextlib.suppress(Exception):
            await db_pool.close()


def main() -> None:
    """Synchronous CLI entrypoint."""
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_bot())


if __name__ == "__main__":
    main()
