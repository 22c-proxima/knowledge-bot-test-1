"""Bilingual Russian/technical natural-language code summarizer via TRIAGE_MODEL."""

from __future__ import annotations

from shared.config import IndexerConfig
from shared.llm import ChatMessage, LLMClient
from shared.logging import get_logger
from shared.prompts import load_prompt

logger = get_logger(__name__)

_SYSTEM_PROMPT = load_prompt("indexer", "code_summary.md")


class CodeSummarizer:
    """Generates semantic Russian/bilingual summaries for `DocKind.CODE` files."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        config: IndexerConfig | None = None,
        max_code_chars: int | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        self._llm = llm
        settings = config if config is not None else IndexerConfig()
        self._max_code_chars = (
            max_code_chars if max_code_chars is not None else settings.summary_max_code_chars
        )
        self._max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else settings.summary_max_output_tokens
        )

    async def summarize_code(
        self,
        *,
        title: str,
        language: str | None,
        folder_path: str,
        code: str,
        doc_id: str | None = None,
    ) -> str | None:
        """Generate a concise code summary using `role='triage'`, returning `None` on failure."""
        if not code.strip():
            return None

        truncated = code
        truncated_note = ""
        if len(code) > self._max_code_chars:
            truncated = code[: self._max_code_chars]
            truncated_note = "\n\n[...файл усечён по длине для генерации описания...]"

        lang_label = language or "text"
        path_label = f"{folder_path}/{title}" if folder_path else title

        messages: list[ChatMessage] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Файл: {path_label}\n"
                    f"Язык: {lang_label}\n\n"
                    f"```{lang_label}\n{truncated}{truncated_note}\n```"
                ),
            },
        ]

        try:
            summary = await self._llm.generate_text(
                "triage",
                messages,
                temperature=0.0,
                max_tokens=self._max_output_tokens,
            )
        except Exception as exc:
            logger.warning(
                "Code summary generation failed; proceeding with raw code chunks only",
                extra={
                    "doc_id": doc_id,
                    "title": title,
                    "language": language,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            return None

        cleaned = summary.strip()
        return cleaned or None
