"""Dual per-chat/topic and per-user throttling backed by Postgres `throttle_state`."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from shared.config import ThrottleConfig
from tg_bot.repository import ThrottleRecord, utc_now

_HOUR_SECONDS = 3600


class ThrottleStore(Protocol):
    """Minimal persistence contract for `throttle_state`."""

    async def get_throttle_state(self, scope_key: str) -> ThrottleRecord | None: ...

    async def record_throttle_hit(
        self,
        *,
        scope_key: str,
        window_seconds: int = _HOUR_SECONDS,
        now: datetime | None = None,
    ) -> ThrottleRecord: ...


class ThrottleDecision(BaseModel):
    """Result of evaluating passive or fast-path throttle limits."""

    model_config = ConfigDict(frozen=True)

    allowed: bool
    reason: str = ""
    scope_key: str | None = None
    retry_after_seconds: float = 0.0


def chat_scope_key(chat_id: int, thread_id: int) -> str:
    """Canonical per-chat/topic passive scope key (`docs/contracts.md` Section 5.1)."""
    return f"chat:{chat_id}:thread:{thread_id}"


def user_scope_key(user_id: int, chat_id: int) -> str:
    """Canonical per-user-in-chat passive scope key (`docs/contracts.md` Section 5.1)."""
    return f"user:{user_id}:chat:{chat_id}"


def fast_user_scope_key(user_id: int, chat_id: int) -> str:
    """Per-user anti-flood scope key for Fast Path (`@mention` / reply to bot)."""
    return f"fast:user:{user_id}:chat:{chat_id}"


class Throttler:
    """Dual throttler enforcing passive limits and gentle fast-path anti-flood."""

    def __init__(
        self,
        store: ThrottleStore,
        config: ThrottleConfig,
        *,
        clock: Callable[[], datetime] = utc_now,
        fast_path_user_cooldown_seconds: int | None = None,
    ) -> None:
        self._store = store
        self._config = config
        self._clock = clock
        if fast_path_user_cooldown_seconds is not None:
            resolved_fast_cd = fast_path_user_cooldown_seconds
        else:
            raw_cd: object = getattr(config, "fast_path_user_cooldown_seconds", 5)
            resolved_fast_cd = (
                raw_cd if isinstance(raw_cd, int) and not isinstance(raw_cd, bool) else 5
            )
        self._fast_path_user_cooldown_seconds = max(0, resolved_fast_cd)

    async def check_passive(
        self,
        *,
        chat_id: int,
        thread_id: int,
        user_id: int,
    ) -> ThrottleDecision:
        """Check passive per-(chat, thread) cooldown + hourly cap AND per-user cooldown."""
        now = self._clock()

        c_key = chat_scope_key(chat_id, thread_id)
        chat_state = await self._store.get_throttle_state(c_key)
        if chat_state is not None:
            if (
                self._config.per_chat_cooldown_seconds > 0
                and chat_state.last_reply_at is not None
            ):
                elapsed = (now - chat_state.last_reply_at).total_seconds()
                if elapsed < self._config.per_chat_cooldown_seconds:
                    return ThrottleDecision(
                        allowed=False,
                        reason="per_chat_cooldown",
                        scope_key=c_key,
                        retry_after_seconds=max(
                            0.0,
                            self._config.per_chat_cooldown_seconds - elapsed,
                        ),
                    )

            window_elapsed = (now - chat_state.window_start_at).total_seconds()
            if (
                window_elapsed < _HOUR_SECONDS
                and chat_state.window_count >= self._config.per_chat_max_per_hour
            ):
                return ThrottleDecision(
                    allowed=False,
                    reason="per_chat_hourly_cap",
                    scope_key=c_key,
                    retry_after_seconds=max(0.0, _HOUR_SECONDS - window_elapsed),
                )

        if self._config.per_user_cooldown_seconds > 0:
            u_key = user_scope_key(user_id, chat_id)
            user_state = await self._store.get_throttle_state(u_key)
            if user_state is not None and user_state.last_reply_at is not None:
                elapsed = (now - user_state.last_reply_at).total_seconds()
                if elapsed < self._config.per_user_cooldown_seconds:
                    return ThrottleDecision(
                        allowed=False,
                        reason="per_user_cooldown",
                        scope_key=u_key,
                        retry_after_seconds=max(
                            0.0,
                            self._config.per_user_cooldown_seconds - elapsed,
                        ),
                    )

        return ThrottleDecision(allowed=True)

    async def record_passive(
        self,
        *,
        chat_id: int,
        thread_id: int,
        user_id: int,
    ) -> None:
        """Record a passive reply against both chat/topic and user scopes."""
        now = self._clock()
        await self._store.record_throttle_hit(
            scope_key=chat_scope_key(chat_id, thread_id),
            window_seconds=_HOUR_SECONDS,
            now=now,
        )
        await self._store.record_throttle_hit(
            scope_key=user_scope_key(user_id, chat_id),
            window_seconds=_HOUR_SECONDS,
            now=now,
        )

    async def check_fast_path(
        self,
        *,
        chat_id: int,
        thread_id: int,
        user_id: int,
    ) -> ThrottleDecision:
        """Check Fast Path throttle: bypasses passive chat cooldown, keeps per-user anti-flood."""
        if not self._config.fast_path_bypasses_throttle:
            passive_decision = await self.check_passive(
                chat_id=chat_id,
                thread_id=thread_id,
                user_id=user_id,
            )
            if not passive_decision.allowed:
                return passive_decision

        if self._fast_path_user_cooldown_seconds <= 0:
            return ThrottleDecision(allowed=True)

        now = self._clock()
        f_key = fast_user_scope_key(user_id, chat_id)
        fast_state = await self._store.get_throttle_state(f_key)
        if fast_state is not None and fast_state.last_reply_at is not None:
            elapsed = (now - fast_state.last_reply_at).total_seconds()
            if elapsed < self._fast_path_user_cooldown_seconds:
                return ThrottleDecision(
                    allowed=False,
                    reason="fast_path_user_antiflood",
                    scope_key=f_key,
                    retry_after_seconds=max(
                        0.0,
                        self._fast_path_user_cooldown_seconds - elapsed,
                    ),
                )

        return ThrottleDecision(allowed=True)

    async def record_fast_path(
        self,
        *,
        chat_id: int,
        thread_id: int,
        user_id: int,
    ) -> None:
        """Record a Fast Path reply against the gentle per-user anti-flood scope."""
        now = self._clock()
        await self._store.record_throttle_hit(
            scope_key=fast_user_scope_key(user_id, chat_id),
            window_seconds=_HOUR_SECONDS,
            now=now,
        )
        if not self._config.fast_path_bypasses_throttle:
            await self.record_passive(
                chat_id=chat_id,
                thread_id=thread_id,
                user_id=user_id,
            )
