"""Role-based async LLM, Embeddings, and optional Reranker client.

Supports both commercial OpenAI-compatible APIs and local Ollama (`/v1`) through
the unified `openai.AsyncOpenAI` SDK, lazily resolving credentials per role so
services never require API keys outside their isolation boundary.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

import httpx
from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel, ConfigDict, ValidationError

from shared.contracts import ModelEndpointConfig, RoleModelConfig
from shared.logging import get_logger

logger = get_logger(__name__)

ChatRole = Literal["triage", "answer"]


class ChatMessage(TypedDict):
    """Minimal chat message dictionary compatible with OpenAI chat completions."""

    role: Literal["system", "user", "assistant", "developer"]
    content: str


class LLMUsage(BaseModel):
    """Token accounting metadata suitable for `audit_log.model_usage`."""

    model_config = ConfigDict(frozen=True)

    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def merged_with(self, other: LLMUsage) -> LLMUsage:
        return LLMUsage(
            model=other.model,
            provider=other.provider,
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


@dataclass(frozen=True, slots=True)
class LLMResult[T]:
    """Result container pairing a model output with token usage metadata."""

    value: T
    usage: LLMUsage
    raw_text: str | None = None


class RerankItem(BaseModel):
    """Single document rerank result."""

    model_config = ConfigDict(frozen=True)

    index: int
    score: float


class LLMError(RuntimeError):
    """Base error raised by the LLM router."""


class StructuredOutputError(LLMError):
    """Raised when structured JSON extraction/validation fails after retries."""

    def __init__(self, message: str, *, raw_output: str, validation_error: str) -> None:
        super().__init__(message)
        self.raw_output = raw_output
        self.validation_error = validation_error


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", flags=re.IGNORECASE)


def _find_balanced_json(text: str) -> str | None:
    """Scan text for the first balanced JSON object `{...}` or array `[...]`."""
    for start_idx, ch in enumerate(text):
        if ch not in "{[":
            continue
        stack: list[str] = ["}" if ch == "{" else "]"]
        in_string = False
        escape = False
        for idx in range(start_idx + 1, len(text)):
            cur = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif cur == "\\":
                    escape = True
                elif cur == '"':
                    in_string = False
                continue

            if cur == '"':
                in_string = True
            elif cur == "{":
                stack.append("}")
            elif cur == "[":
                stack.append("]")
            elif cur in "}]":
                if not stack or cur != stack[-1]:
                    break
                stack.pop()
                if not stack:
                    candidate = text[start_idx : idx + 1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except json.JSONDecodeError:
                        break
    return None


def extract_json_payload(raw_text: str) -> str:
    """Resiliently extract a JSON object/array string from an LLM response.

    Handles:
    - `<think>...</think>` reasoning preambles (e.g. Ollama `qwen3`)
    - Markdown fenced blocks (```` ```json ... ``` ```` or ```` ``` ... ``` ````)
    - Leading/trailing prose surrounding a valid JSON object/array
    """
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    if not cleaned:
        raise ValueError("Empty model output after stripping reasoning tags.")

    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        pass

    for match in _FENCED_JSON_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            nested = _find_balanced_json(candidate)
            if nested is not None:
                return nested

    balanced = _find_balanced_json(cleaned)
    if balanced is not None:
        return balanced

    raise ValueError("No valid JSON object or array found in model output.")


def _inject_json_schema_instruction(
    messages: Sequence[ChatMessage],
    response_model: type[BaseModel],
) -> list[dict[str, str]]:
    schema_str = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
    instruction = (
        "Respond ONLY with a single valid JSON object conforming strictly to this JSON Schema. "
        "Do not wrap the JSON in markdown fences or include extra commentary.\n"
        f"JSON Schema: {schema_str}"
    )

    out = [{"role": m["role"], "content": m["content"]} for m in messages]
    if out and out[0]["role"] in ("system", "developer"):
        out[0] = {
            "role": out[0]["role"],
            "content": f"{out[0]['content']}\n\n{instruction}",
        }
    else:
        out.insert(0, {"role": "system", "content": instruction})
    return out


class LLMClient:
    """Role-based async client for embeddings, chat generation, structured JSON, and reranking."""

    def __init__(
        self,
        config: RoleModelConfig,
        *,
        env_getter: Callable[[str], str | None] = os.environ.get,
    ) -> None:
        self._config = config
        self._env_getter = env_getter
        self._clients: dict[str, AsyncOpenAI] = {}
        self._rerank_http: httpx.AsyncClient | None = None

    @property
    def config(self) -> RoleModelConfig:
        return self._config

    @property
    def has_reranker(self) -> bool:
        return self._config.reranker is not None

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close all lazily initialized HTTP/OpenAI clients."""
        for client in self._clients.values():
            await client.close()
        self._clients.clear()
        if self._rerank_http is not None:
            await self._rerank_http.aclose()
            self._rerank_http = None

    def _endpoint_for(self, role: Literal["embedding", "triage", "answer"]) -> ModelEndpointConfig:
        if role == "embedding":
            return self._config.embedding
        if role == "triage":
            return self._config.triage
        return self._config.answer

    def _resolve_api_key(self, endpoint: ModelEndpointConfig) -> str:
        if endpoint.provider == "ollama":
            if endpoint.api_key_env:
                raw = (self._env_getter(endpoint.api_key_env) or "").strip()
                if raw:
                    return raw
            return "ollama"

        if endpoint.api_key_env is None:
            return "not-required"

        raw = (self._env_getter(endpoint.api_key_env) or "").strip()
        if not raw:
            raise LLMError(
                f"API key environment variable '{endpoint.api_key_env}' is required "
                f"for model '{endpoint.model}' ({endpoint.base_url})."
            )
        return raw

    def _get_client(self, role: Literal["embedding", "triage", "answer"]) -> AsyncOpenAI:
        existing = self._clients.get(role)
        if existing is not None:
            return existing

        endpoint = self._endpoint_for(role)
        client = AsyncOpenAI(
            base_url=endpoint.base_url,
            api_key=self._resolve_api_key(endpoint),
            timeout=endpoint.timeout_s,
            max_retries=endpoint.max_retries,
        )
        self._clients[role] = client
        return client

    @staticmethod
    def _extra_body(endpoint: ModelEndpointConfig) -> dict[str, Any] | None:
        if endpoint.provider == "ollama" and endpoint.num_ctx is not None:
            return {"options": {"num_ctx": endpoint.num_ctx}}
        return None

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
    ) -> list[list[float]]:
        """Embed a sequence of texts using the configured `embedding` role model."""
        if not texts:
            return []
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        endpoint = self._config.embedding
        expected_dims = endpoint.dimensions
        client = self._get_client("embedding")
        extra_body = self._extra_body(endpoint)

        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            kwargs: dict[str, Any] = {
                "model": endpoint.model,
                "input": batch,
            }
            if endpoint.send_dimensions_param and expected_dims is not None:
                kwargs["dimensions"] = expected_dims
            if extra_body is not None:
                kwargs["extra_body"] = extra_body

            response = await client.embeddings.create(**kwargs)
            ordered = sorted(response.data, key=lambda item: item.index)
            if len(ordered) != len(batch):
                raise LLMError(
                    f"Embedding provider returned {len(ordered)} vectors for {len(batch)} inputs."
                )

            for item in ordered:
                vec = [float(x) for x in item.embedding]
                if expected_dims is not None and len(vec) != expected_dims:
                    raise LLMError(
                        f"Embedding dimension mismatch for model '{endpoint.model}': "
                        f"expected {expected_dims}, got {len(vec)}."
                    )
                vectors.append(vec)

        return vectors

    async def _chat_complete(
        self,
        role: ChatRole,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> tuple[str, LLMUsage]:
        endpoint = self._endpoint_for(role)
        client = self._get_client(role)

        kwargs: dict[str, Any] = {
            "model": endpoint.model,
            "messages": list(messages),
            "temperature": endpoint.temperature if temperature is None else temperature,
        }
        token_limits = [
            value for value in (max_tokens, endpoint.max_output_tokens) if value is not None
        ]
        if token_limits:
            kwargs["max_tokens"] = min(token_limits)

        extra_body = self._extra_body(endpoint)
        if extra_body is not None:
            kwargs["extra_body"] = extra_body

        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = await client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            err_lower = str(exc).lower()
            if json_mode and any(
                kw in err_lower for kw in ("response_format", "json_object", "json mode")
            ):
                logger.warning(
                    "Endpoint rejected response_format=json_object; retrying without it",
                    extra={"role": role, "model": endpoint.model, "provider": endpoint.provider},
                )
                kwargs.pop("response_format", None)
                response = await client.chat.completions.create(**kwargs)
            else:
                raise

        if not response.choices:
            raise LLMError(f"Model '{endpoint.model}' returned no choices.")

        content = response.choices[0].message.content or ""
        usage_obj = response.usage
        usage = LLMUsage(
            model=endpoint.model,
            provider=endpoint.provider,
            prompt_tokens=int(usage_obj.prompt_tokens) if usage_obj else 0,
            completion_tokens=int(usage_obj.completion_tokens) if usage_obj else 0,
            total_tokens=int(usage_obj.total_tokens) if usage_obj else 0,
        )
        return content, usage

    async def generate_text_with_usage(
        self,
        role: ChatRole,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult[str]:
        """Generate free-form text and return both content and token usage."""
        raw_messages = [{"role": m["role"], "content": m["content"]} for m in messages]
        text, usage = await self._chat_complete(
            role,
            raw_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
        )
        cleaned = _THINK_BLOCK_RE.sub("", text).strip()
        return LLMResult(value=cleaned, usage=usage, raw_text=text)

    async def generate_text(
        self,
        role: ChatRole,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate free-form text using the requested role (`triage` or `answer`)."""
        result = await self.generate_text_with_usage(
            role,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return result.value

    async def generate_structured_with_usage[T: BaseModel](
        self,
        role: ChatRole,
        messages: Sequence[ChatMessage],
        response_model: type[T],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_parse_retries: int | None = None,
    ) -> LLMResult[T]:
        """Generate and validate a structured Pydantic output with resilient JSON recovery."""
        conversation = _inject_json_schema_instruction(messages, response_model)
        endpoint = self._endpoint_for(role)
        total_usage = LLMUsage(model=endpoint.model, provider=endpoint.provider)
        if max_parse_retries is None:
            max_parse_retries = endpoint.structured_output_retries
        if max_parse_retries < 0:
            raise ValueError("max_parse_retries must be non-negative")

        last_raw = ""
        last_error = ""

        for attempt in range(max_parse_retries + 1):
            raw_text, step_usage = await self._chat_complete(
                role,
                conversation,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
            total_usage = total_usage.merged_with(step_usage)
            last_raw = raw_text

            try:
                json_str = extract_json_payload(raw_text)
                parsed = response_model.model_validate_json(json_str)
                return LLMResult(value=parsed, usage=total_usage, raw_text=raw_text)
            except (ValueError, ValidationError) as exc:
                last_error = str(exc)
                logger.warning(
                    "Structured output parsing failed",
                    extra={
                        "role": role,
                        "model": endpoint.model,
                        "target_schema": response_model.__name__,
                        "attempt": attempt + 1,
                        "max_attempts": max_parse_retries + 1,
                    },
                )
                if attempt < max_parse_retries:
                    conversation.append({"role": "assistant", "content": raw_text})
                    conversation.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response did not match the required JSON Schema.\n"
                                f"Validation error: {last_error}\n"
                                "Return ONLY a valid JSON object matching the schema."
                            ),
                        }
                    )

        raise StructuredOutputError(
            f"Failed to parse {response_model.__name__} from role '{role}' "
            f"after {max_parse_retries + 1} attempts: {last_error}",
            raw_output=last_raw,
            validation_error=last_error,
        )

    async def generate_structured[T: BaseModel](
        self,
        role: ChatRole,
        messages: Sequence[ChatMessage],
        response_model: type[T],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_parse_retries: int | None = None,
    ) -> T:
        """Generate and validate a structured Pydantic model from the requested role."""
        result = await self.generate_structured_with_usage(
            role,
            messages,
            response_model,
            temperature=temperature,
            max_tokens=max_tokens,
            max_parse_retries=max_parse_retries,
        )
        return result.value

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankItem]:
        """Optional cross-encoder reranking hook for compatible `/rerank` endpoints."""
        endpoint = self._config.reranker
        if endpoint is None:
            raise LLMError("Reranker endpoint is not configured in RoleModelConfig.")
        if not documents:
            return []

        if self._rerank_http is None:
            self._rerank_http = httpx.AsyncClient(timeout=endpoint.timeout_s)

        base = endpoint.base_url.rstrip("/")
        url = base if base.endswith("/rerank") else f"{base}/rerank"

        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = self._resolve_api_key(endpoint)
        if api_key not in ("ollama", "not-required"):
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": endpoint.model,
            "query": query,
            "documents": list(documents),
            "top_n": min(top_n, len(documents)) if top_n is not None else len(documents),
        }

        response = await self._rerank_http.post(url, json=payload, headers=headers)
        response.raise_for_status()
        body = response.json()

        raw_results = body.get("results") or body.get("data") or []
        items: list[RerankItem] = []
        for entry in raw_results:
            idx = int(entry["index"])
            score_val = entry.get("relevance_score", entry.get("score", 0.0))
            items.append(RerankItem(index=idx, score=float(score_val)))

        items.sort(key=lambda item: item.score, reverse=True)
        return items
