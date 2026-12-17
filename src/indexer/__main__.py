"""CLI entry point for the indexer service (`python -m indexer`)."""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from collections.abc import Callable, Sequence

from indexer.repository import IndexerRepository
from indexer.summarizer import CodeSummarizer
from indexer.worker import IndexerWorker
from shared.config import load_config
from shared.db import DatabasePool
from shared.llm import LLMClient
from shared.logging import configure_logging, get_logger
from shared.qdrant_schema import create_qdrant_client

logger = get_logger(__name__)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="indexer",
        description="Knowledge-Bot async document indexing worker service.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to config.yaml (overrides CONFIG_PATH).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Drain all currently claimable due jobs and exit.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def _install_signal_handlers(loop: asyncio.AbstractEventLoop, stop_event: asyncio.Event) -> None:
    def _request_stop(sig_name: str) -> None:
        if not stop_event.is_set():
            logger.info("Received shutdown signal", extra={"signal": sig_name})
            stop_event.set()

    def _make_fallback(sig_name: str) -> Callable[[int, object], None]:
        def _handler(_signum: int, _frame: object) -> None:
            _request_stop(sig_name)

        return _handler

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop, sig.name)
        except NotImplementedError:
            signal.signal(sig, _make_fallback(sig.name))


async def _run(args: argparse.Namespace) -> int:
    loaded = load_config(args.config)
    configure_logging(
        loaded.app.runtime.log_level,
        json_logs=loaded.app.runtime.json_logs,
        service="indexer",
    )

    dsn = loaded.resolve_postgres_dsn("indexer")
    concurrency = loaded.app.indexer.worker_concurrency
    pool_max = max(5, concurrency * 2 + 2)

    stop_event = asyncio.Event()
    _install_signal_handlers(asyncio.get_running_loop(), stop_event)

    qdrant = create_qdrant_client(
        loaded.env.qdrant_url,
        loaded.env.get_qdrant_api_key(),
    )

    try:
        async with (
            DatabasePool(dsn, min_size=1, max_size=pool_max) as pool,
            LLMClient(loaded.app.llm) as llm,
        ):
            repository = IndexerRepository(pool)
            summarizer = CodeSummarizer(llm)
            worker = IndexerWorker(
                repository=repository,
                qdrant=qdrant,
                llm=llm,
                role_config=loaded.app.llm,
                indexer_config=loaded.app.indexer,
                summarizer=summarizer,
                embed_batch_size=loaded.app.indexer.embed_batch_size,
                qdrant_batch_size=loaded.app.indexer.qdrant_batch_size,
            )

            if args.once:
                stats = await worker.run_once(stop_event)
                return 1 if stats.failed > 0 else 0

            await worker.run_forever(stop_event)
            return 0
    finally:
        await qdrant.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
