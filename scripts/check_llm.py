"""Check text and structured output through the real project client, without DB/Telegram.

Run in an environment with the bot dependencies installed (pip install -e ".[bot]"):
    python scripts/check_llm.py --config config.yaml --env-file .env

Only synthetic test content is sent. Keys and raw provider errors are never printed.
Embeddings are intentionally not tested by this command.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
from uuid import UUID

from dotenv import dotenv_values

from shared.config import load_app_config
from shared.contracts import DocKind, RetrievedContext, TriageResult
from shared.llm import LLMClient
from tg_bot.prompts import build_triage_messages


async def check(config_path: Path, env_file: Path) -> None:
    config = load_app_config(config_path)
    values = {key: value for key, value in dotenv_values(env_file).items() if value is not None}
    values.update(os.environ)
    # Validate both keys before making either request.
    for role in ("answer", "triage"):
        endpoint = getattr(config.llm, role)
        if endpoint.api_key_env and not values.get(endpoint.api_key_env, "").strip():
            raise ValueError(f"Missing environment variable: {endpoint.api_key_env}")
        print(f"{role}: {endpoint.model} at {endpoint.base_url}", flush=True)

    async with LLMClient(config.llm, env_getter=values.get) as client:
        answer = await client.generate_text_with_usage(
            "answer",
            [
                {"role": "system", "content": "Отвечай по-русски, только по данному факту."},
                {
                    "role": "user",
                    "content": (
                        "Факт: тестовый бот ждёт 300 секунд перед пассивным ответом. "
                        "Сколько секунд он ждёт? Ответь одним коротким предложением."
                    ),
                },
            ],
            max_tokens=2048,
        )
        if "300" not in answer.value:
            raise ValueError("Text check: expected the supplied fact (300 seconds) in the answer")
        print(f"PASS: answer contains supplied fact; tokens={answer.usage.total_tokens}", flush=True)

        context = RetrievedContext(
            doc_id="smoke-test-only",
            section_id=UUID("00000000-0000-0000-0000-000000000001"),
            title="Тестовая инструкция",
            doc_kind=DocKind.MARKDOWN,
            heading_path=["Задержка ответа"],
            content="Тестовый бот ждёт 300 секунд перед пассивным ответом.",
            score=0.9,
        )
        triage = await client.generate_structured_with_usage(
            "triage",
            build_triage_messages(
                "Сколько секунд тестовый бот ждёт перед пассивным ответом?", [], [context]
            ),
            TriageResult,
            max_tokens=2048,
            max_parse_retries=1,
        )
        if not (triage.value.is_question and triage.value.needs_kb):
            raise ValueError("Triage check: expected a KB question about the supplied fact")
        if triage.value.is_addressed_to_human_only:
            raise ValueError("Triage check: incorrectly classified as human-only")
        print(
            f"PASS: triage JSON validated and classification correct; tokens={triage.usage.total_tokens}",
            flush=True,
        )
    print("Embeddings: NOT TESTED (separate provider/model required).", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    try:
        asyncio.run(check(args.config, args.env_file))
    except Exception as exc:
        # SDK exceptions may include response bodies. Do not dump them or tracebacks.
        status = getattr(exc, "status_code", None)
        suffix = f" (HTTP {status})" if isinstance(status, int) else ""
        print(f"FAIL: {type(exc).__name__}{suffix}; no credentials or provider body logged.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
