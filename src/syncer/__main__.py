"""CLI entry point for the syncer service (`python -m syncer`)."""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from collections.abc import Callable, Sequence

from shared.config import load_config
from shared.db import DatabasePool, require_knowledge_bases
from shared.logging import configure_logging, get_logger
from syncer.repository import SyncerRepository
from syncer.runner import SyncerRunner, build_sources

logger = get_logger(__name__)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="syncer",
        description="Knowledge-Bot ingestion syncer service.",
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
        help="Run a single sync cycle and exit.",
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
            # Fallback on platforms without loop signal handler support.
            signal.signal(sig, _make_fallback(sig.name))


async def _run(args: argparse.Namespace) -> int:
    loaded = load_config(args.config)
    configure_logging(
        loaded.app.runtime.log_level,
        json_logs=loaded.app.runtime.json_logs,
        service="syncer",
    )

    dsn = loaded.resolve_postgres_dsn("syncer")
    sources = build_sources(loaded.app.sources)

    stop_event = asyncio.Event()
    _install_signal_handlers(asyncio.get_running_loop(), stop_event)

    async with DatabasePool(dsn, min_size=1, max_size=5) as pool:
        await require_knowledge_bases(pool, [kb.id for kb in loaded.app.knowledge_bases])
        repository = SyncerRepository(pool)
        runner = SyncerRunner(
            repository=repository,
            sources=sources,
            poll_interval_seconds=loaded.app.sources.poll_interval_seconds,
        )

        if args.once:
            summary = await runner.run_once()
            return 1 if summary.total_errors > 0 else 0

        await runner.run_forever(stop_event)
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
