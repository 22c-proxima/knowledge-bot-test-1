"""Canonical cross-service contracts for knowledge-bot (v1.0).

Owned exclusively by the Architect-Reviewer. Keep strictly synchronized with
``docs/contracts.md``.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SourceType(StrEnum):
    GDRIVE = "gdrive"
    LOCAL_MD = "local_md"
    WEB = "web"


class DocKind(StrEnum):
    MARKDOWN = "markdown"
    CODE = "code"


class JobType(StrEnum):
    UPSERT = "upsert"
    DELETE = "delete"


class JobStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


class PendingQuestionStatus(StrEnum):
    DEBOUNCING = "debouncing"
    WAITING_HUMAN = "waiting_human"
    JUDGING = "judging"
    ANSWERED = "answered"
    SHADOW_LOGGED = "shadow_logged"
    RESOLVED_BY_HUMAN = "resolved_by_human"
    SKIPPED = "skipped"
    DELETED = "deleted"
    EXPIRED = "expired"


class AuditEventType(StrEnum):
    FAST_PATH_ANSWER = "fast_path_answer"
    PASSIVE_ANSWER = "passive_answer"
    SHADOW_ANSWER = "shadow_answer"
    TRIAGE_SKIP = "triage_skip"
    JUDGE_SKIP = "judge_skip"
    THROTTLED = "throttled"
    DELETED_BEFORE_REPLY = "deleted_before_reply"
    ERROR = "error"


class GDriveAuthMode(StrEnum):
    PUBLIC = "public"
    SERVICE_ACCOUNT = "service_account"
    OAUTH2 = "oauth2"


class NormalizedDocument(BaseModel):
    """Canonical output emitted by any KnowledgeSource plugin."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = Field(default="default", pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    source_id: str = Field(default="default", pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    source_type: SourceType
    external_id: str
    title: str
    raw_content: str
    content_hash: str  # sha256 hex of normalized raw_content
    doc_kind: DocKind
    mime_type: str = "text/markdown"
    language: str | None = None
    folder_path: str = ""
    source_url: str | None = None
    source_modified_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        if self.kb_id == self.source_id == "default":
            return f"{self.source_type.value}:{self.external_id}"
        return f"kb:{self.kb_id}:{self.source_type.value}:{self.source_id}:{self.external_id}"


@runtime_checkable
class KnowledgeSource(Protocol):
    """Pluggable ingestion source contract implemented inside syncer."""

    @property
    def source_type(self) -> SourceType: ...

    @property
    def kb_id(self) -> str: ...

    @property
    def source_id(self) -> str: ...

    def list_documents(self) -> AsyncIterator[NormalizedDocument]:
        """Yield all currently active documents from the source.

        Syncer detects deletions by reconciling yielded doc_ids against
        PostgreSQL for this source_type.
        """
        ...

    async def healthcheck(self) -> bool: ...


class SourceAttribution(BaseModel):
    """Version-pinned attribution carried with indexed parent sections."""

    model_config = ConfigDict(frozen=True)
    license_name: str = Field(min_length=1, max_length=160)
    license_url: str = Field(min_length=1, max_length=2048)
    attribution_url: str = Field(min_length=1, max_length=2048)
    revision_url: str = Field(min_length=1, max_length=2048)
    changes: str | None = Field(default=None, max_length=500)


class SectionRecord(BaseModel):
    """Parent section stored in PostgreSQL doc_sections."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = "default"
    attribution: SourceAttribution | None = None

    section_id: UUID
    doc_id: str
    doc_version: int
    section_order: int
    heading_path: list[str] = Field(default_factory=list)
    heading_anchor: str | None = None
    section_url: str | None = None
    content: str
    code_summary: str | None = None
    token_count: int


class ChunkPayload(BaseModel):
    """Child chunk payload stored in Qdrant."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = "default"
    source_id: str = "default"

    doc_id: str
    doc_version: int
    section_id: UUID
    source_type: SourceType
    doc_kind: DocKind
    title: str
    folder_path: str = ""
    heading_path: list[str] = Field(default_factory=list)
    breadcrumb: str
    source_url: str | None = None
    section_url: str | None = None
    chunk_index: int
    chunk_text: str
    is_code_summary: bool = False
    language: str | None = None


class IndexJob(BaseModel):
    """Typed mirror of a PostgreSQL `index_jobs` row shared by syncer and indexer."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = "default"

    job_id: int
    doc_id: str
    job_type: JobType
    target_version: int
    status: JobStatus
    attempts: int
    max_attempts: int
    run_after: datetime
    locked_at: datetime | None = None
    locked_by: str | None = None
    last_error: str | None = None
    created_at: datetime
    updated_at: datetime


class SearchHit(BaseModel):
    """Typed Qdrant child-chunk search hit (ranked by RRF or dense fallback)."""

    model_config = ConfigDict(frozen=True)

    point_id: str
    score: float
    payload: ChunkPayload


class HybridSearchResult(BaseModel):
    """Combined hybrid RRF ranking + absolute dense cosine score for Retrieval-First gating."""

    model_config = ConfigDict(frozen=True)

    hits: list[SearchHit] = Field(default_factory=list)
    top_dense_score: float = 0.0  # Absolute Cosine similarity [0..1] for gating
    top_rrf_score: float = 0.0  # Highest fused RRF rank score


class RetrievedContext(BaseModel):
    """Parent-expanded context unit passed to Answer/Triage prompts."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = "default"
    attribution: SourceAttribution | None = None

    doc_id: str
    section_id: UUID
    title: str
    doc_kind: DocKind
    heading_path: list[str]
    source_url: str | None = None
    section_url: str | None = None
    content: str
    code_summary: str | None = None
    score: float


class TriageResult(BaseModel):
    """Structured output from TRIAGE_MODEL for passive chat messages."""

    model_config = ConfigDict(frozen=True)

    is_question: bool
    needs_kb: bool
    is_addressed_to_human_only: bool
    confidence: float = Field(ge=0.0, le=1.0)
    standalone_query: str = ""
    reason: str = ""


class JudgeResult(BaseModel):
    """Structured output from TRIAGE_MODEL after the 5-minute human wait window."""

    model_config = ConfigDict(frozen=True)

    already_answered: bool
    answer_still_needed: bool
    actively_discussed: bool = False
    human_resolver_message_id: int | None = None
    reason: str = ""


class PendingQuestion(BaseModel):
    """Mirror of PostgreSQL pending_questions row."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = "default"

    id: int
    chat_id: int
    thread_id: int = 0
    trigger_message_id: int
    merged_message_ids: list[int] = Field(default_factory=list)
    user_id: int
    question_text: str
    status: PendingQuestionStatus
    top_retrieval_score: float | None = None
    retrieved_section_ids: list[UUID] = Field(default_factory=list)
    triage_confidence: float | None = None
    triage_reason: str | None = None
    debounce_until: datetime
    due_at: datetime
    expires_at: datetime | None = None
    snooze_count: int = 0
    bot_reply_message_id: int | None = None


class ModelEndpointConfig(BaseModel):
    """Single role model config supporting Cloud OpenAI-compatible & Ollama."""

    model_config = ConfigDict(frozen=True)

    provider: Literal["openai_compatible", "ollama"] = "openai_compatible"
    base_url: str
    api_key_env: str | None = None  # Env var name; None for local Ollama
    model: str
    dimensions: int | None = None  # Required for embedding role (collection & length check)
    send_dimensions_param: bool = (
        False  # Opt-in: pass `dimensions=` to embeddings.create() (OpenAI Matryoshka)
    )
    num_ctx: int | None = None  # Explicit context window sent via extra_body for Ollama
    temperature: float = 0.0
    timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    max_output_tokens: int | None = Field(default=None, ge=1)
    structured_output_retries: int = Field(default=2, ge=0)


class RoleModelConfig(BaseModel):
    """Role-based LLM & Embedding routing configuration."""

    model_config = ConfigDict(frozen=True)

    embedding: ModelEndpointConfig
    triage: ModelEndpointConfig
    answer: ModelEndpointConfig
    reranker: ModelEndpointConfig | None = None

    @model_validator(mode="after")
    def _validate_embedding_dimensions(self) -> RoleModelConfig:
        if self.embedding.dimensions is None or self.embedding.dimensions <= 0:
            raise ValueError("embedding.dimensions must be a positive integer")
        return self

    def qdrant_collection_name(self, kb_id: str | None = None) -> str:
        assert self.embedding.dimensions is not None
        slug = re.sub(r"[^a-z0-9]+", "_", self.embedding.model.lower()).strip("_")[:48]
        if kb_id is not None:
            if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", kb_id):
                raise ValueError("Invalid knowledge base ID")
            return f"kb_{kb_id}_{slug}_d{self.embedding.dimensions}"
        return f"kb_{slug}_d{self.embedding.dimensions}"


class LocalMarkdownSourceConfig(BaseModel):
    """Configuration for LocalMarkdownSource."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = Field(default="default", pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    source_id: str = Field(default="default", pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    type: Literal["local_md"] = "local_md"
    root_dir: str
    base_url: str | None = None
    ignore_patterns: list[str] | None = None
    max_markdown_bytes: int = Field(default=10_485_760, ge=1024)


class GDriveSourceConfig(BaseModel):
    """Configuration for authenticated or anonymous public Google Drive sources."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = Field(default="default", pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    source_id: str = Field(default="default", pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    type: Literal["gdrive"] = "gdrive"
    auth_mode: GDriveAuthMode = GDriveAuthMode.SERVICE_ACCOUNT
    credentials_env: str = "GOOGLE_SERVICE_ACCOUNT_JSON"  # File path OR inline JSON
    root_folder_ids: list[str] = Field(min_length=1)
    include_shared_drives: bool = True
    export_gdocs_as: Literal["text/markdown", "text/html"] = "text/markdown"
    max_retries: int = Field(default=5, ge=0)
    retry_base_delay_seconds: float = Field(default=1.0, gt=0)
    max_markdown_bytes: int = Field(default=10485760, ge=1024)
    public_timeout_s: float = Field(default=30.0, gt=0)
    public_request_delay_seconds: float = Field(default=1.0, ge=0)
    public_max_depth: int = Field(default=8, ge=0, le=32)
    public_max_items: int = Field(default=500, ge=1)
    public_max_listing_bytes: int = Field(default=5242880, ge=1024)


class MediaWikiSourceConfig(BaseModel):
    """Public MediaWiki API; fixed revisions, main namespace, no generic crawler."""

    model_config = ConfigDict(frozen=True)
    type: Literal["web"] = "web"
    adapter: Literal["mediawiki"] = "mediawiki"
    kb_id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    source_id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    api_url: str
    expected_license: str = Field(min_length=1)
    license_url: str
    excluded_titles: list[str] = Field(default_factory=list)
    request_interval_seconds: float = Field(default=10.0, ge=0)
    min_sync_interval_seconds: float = Field(default=86400.0, ge=0)
    request_timeout_s: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_base_delay_seconds: float = Field(default=2.0, ge=0)
    maxlag_seconds: int = Field(default=5, ge=1)
    batch_size: int = Field(default=20, ge=1, le=50)
    max_pages: int = Field(default=500, ge=1)
    max_response_bytes: int = Field(default=8388608, ge=1024)
    max_article_bytes: int = Field(default=1048576, ge=1024)

    @model_validator(mode="after")
    def validate_endpoint(self):
        from urllib.parse import urlsplit

        parsed = urlsplit(self.api_url)
        try:
            valid = (
                parsed.scheme == "https"
                and bool(parsed.hostname)
                and parsed.port in (None, 443)
                and not parsed.username
                and not parsed.password
                and not parsed.query
                and not parsed.fragment
                and parsed.path.endswith("/api.php")
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(
                "MediaWiki requires a public HTTPS api.php URL without credentials/query"
            )
        license_url = urlsplit(self.license_url)
        if license_url.scheme != "https" or not license_url.hostname:
            raise ValueError("A verified HTTPS license URL is required")
        return self


SourceConfig = Annotated[
    LocalMarkdownSourceConfig | GDriveSourceConfig | MediaWikiSourceConfig,
    Field(discriminator="type"),
]
