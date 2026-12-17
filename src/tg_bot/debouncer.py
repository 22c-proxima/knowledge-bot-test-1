"""Per-(chat, thread, user) async message debouncer for the Passive Watcher funnel."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field

from shared.logging import get_logger
from tg_bot.repository import utc_now

logger = get_logger(__name__)

DebounceKey = tuple[int, int, int]  # (chat_id, thread_id, user_id)


class DebouncedBatch(BaseModel):
    """Merged consecutive messages from one author in one topic."""

    model_config = ConfigDict(frozen=True)

    chat_id: int
    thread_id: int = 0
    user_id: int
    username: str | None = None
    trigger_message_id: int
    merged_message_ids: list[int] = Field(default_factory=list)
    text: str
    first_at: datetime
    last_at: datetime


@dataclass(slots=True)
class _DebounceBucket:
    chat_id: int
    thread_id: int
    user_id: int
    username: str | None
    first_at: datetime
    last_at: datetime
    due_at: datetime
    parts: list[tuple[int, str]] = field(default_factory=list)

    def to_batch(self) -> DebouncedBatch:
        merged_ids = [msg_id for msg_id, _ in self.parts]
        merged_text = "\n".join(text.strip() for _, text in self.parts if text.strip())
        return DebouncedBatch(
            chat_id=self.chat_id,
            thread_id=self.thread_id,
            user_id=self.user_id,
            username=self.username,
            trigger_message_id=merged_ids[0],
            merged_message_ids=merged_ids,
            text=merged_text,
            first_at=self.first_at,
            last_at=self.last_at,
        )


class MessageDebouncer:
    """Buffers consecutive messages per `(chat_id, thread_id, user_id)` before passive triage."""

    def __init__(
        self,
        *,
        debounce_seconds: float,
        on_flush: Callable[[DebouncedBatch], Awaitable[None]],
        clock: Callable[[], datetime] = utc_now,
        auto_schedule: bool = True,
    ) -> None:
        self._debounce_seconds = max(0.0, float(debounce_seconds))
        self._on_flush = on_flush
        self._clock = clock
        self._auto_schedule = auto_schedule
        self._buckets: dict[DebounceKey, _DebounceBucket] = {}
        self._timers: dict[DebounceKey, asyncio.Task[None]] = {}
        self._inflight: set[asyncio.Task[bool]] = set()
        self._closed = False

    @property
    def pending_count(self) -> int:
        """Return number of currently buffered debounce keys."""
        return len(self._buckets)

    async def add_message(
        self,
        *,
        chat_id: int,
        thread_id: int,
        user_id: int,
        message_id: int,
        text: str,
        username: str | None = None,
    ) -> None:
        """Add a message to the author's debounce bucket and reset its timer."""
        if self._closed:
            return

        cleaned = text.strip()
        if not cleaned:
            return

        now = self._clock()
        if self._debounce_seconds <= 0.0:
            batch = DebouncedBatch(
                chat_id=chat_id,
                thread_id=thread_id,
                user_id=user_id,
                username=username,
                trigger_message_id=message_id,
                merged_message_ids=[message_id],
                text=cleaned,
                first_at=now,
                last_at=now,
            )
            await self._on_flush(batch)
            return

        key: DebounceKey = (chat_id, thread_id, user_id)
        due_at = now + timedelta(seconds=self._debounce_seconds)
        bucket = self._buckets.get(key)

        if bucket is None:
            self._buckets[key] = _DebounceBucket(
                chat_id=chat_id,
                thread_id=thread_id,
                user_id=user_id,
                username=username,
                first_at=now,
                last_at=now,
                due_at=due_at,
                parts=[(message_id, cleaned)],
            )
        else:
            bucket.parts.append((message_id, cleaned))
            bucket.last_at = now
            bucket.due_at = due_at
            if username is not None:
                bucket.username = username

        if self._auto_schedule:
            self._reschedule_timer(key)

    def update_message(
        self,
        *,
        chat_id: int,
        thread_id: int,
        user_id: int,
        message_id: int,
        new_text: str,
    ) -> bool:
        """Update text of a message currently buffered in the debounce window."""
        key: DebounceKey = (chat_id, thread_id, user_id)
        bucket = self._buckets.get(key)
        if bucket is None:
            return False

        cleaned = new_text.strip()
        for idx, (existing_id, _) in enumerate(bucket.parts):
            if existing_id == message_id:
                bucket.parts[idx] = (message_id, cleaned)
                return True
        return False

    def _reschedule_timer(self, key: DebounceKey) -> None:
        existing = self._timers.pop(key, None)
        if existing is not None and not existing.done():
            existing.cancel()

        task = asyncio.create_task(self._timer_worker(key), name=f"debounce-{key}")
        self._timers[key] = task

    async def _timer_worker(self, key: DebounceKey) -> None:
        try:
            await asyncio.sleep(self._debounce_seconds)
        except asyncio.CancelledError:
            return

        self._timers.pop(key, None)
        flush_task = asyncio.create_task(self._flush_key(key), name=f"debounce-flush-{key}")
        self._inflight.add(flush_task)
        flush_task.add_done_callback(self._inflight.discard)

    async def _flush_key(self, key: DebounceKey) -> bool:
        bucket = self._buckets.pop(key, None)
        if bucket is None:
            return False

        batch = bucket.to_batch()
        if not batch.text:
            return False

        try:
            await self._on_flush(batch)
        except Exception:
            logger.exception(
                "Error while flushing debounced batch",
                extra={
                    "chat_id": batch.chat_id,
                    "thread_id": batch.thread_id,
                    "user_id": batch.user_id,
                    "trigger_message_id": batch.trigger_message_id,
                },
            )
        return True

    async def flush_due(self) -> int:
        """Flush all buckets whose `due_at <= clock()` (ideal for deterministic unit tests)."""
        now = self._clock()
        due_keys = [key for key, bucket in self._buckets.items() if bucket.due_at <= now]
        flushed = 0
        for key in due_keys:
            timer = self._timers.pop(key, None)
            if timer is not None and not timer.done():
                timer.cancel()
            if await self._flush_key(key):
                flushed += 1
        return flushed

    async def flush_all(self) -> int:
        """Cancel all timers and flush every currently buffered bucket."""
        keys = list(self._buckets.keys())
        flushed = 0
        for key in keys:
            timer = self._timers.pop(key, None)
            if timer is not None and not timer.done():
                timer.cancel()
            if await self._flush_key(key):
                flushed += 1
        return flushed

    async def close(self, *, flush: bool = False) -> None:
        """Gracefully stop all pending debounce timers and optionally flush remaining batches."""
        self._closed = True
        timers = list(self._timers.values())
        self._timers.clear()
        for task in timers:
            if not task.done():
                task.cancel()
        if timers:
            with contextlib.suppress(Exception):
                await asyncio.gather(*timers, return_exceptions=True)

        if flush:
            await self.flush_all()
        else:
            self._buckets.clear()

        if self._inflight:
            inflight = list(self._inflight)
            self._inflight.clear()
            await asyncio.gather(*inflight, return_exceptions=True)
