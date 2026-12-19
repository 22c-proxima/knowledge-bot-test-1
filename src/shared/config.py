"""YAML + environment configuration loader for knowledge-bot services."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from shared.contracts import RoleModelConfig, SourceConfig

ServiceName = Literal["syncer", "indexer", "bot"]

DEFAULT_CODE_EXTENSIONS: tuple[str, ...] = (
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".go",
    ".rs",
    ".sql",
    ".yaml",
    ".yml",
    ".sh",
    ".dockerfile",
)


class RuntimeConfig(BaseModel):
    """Runtime logging and process behavior settings."""

    model_config = ConfigDict(frozen=True)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    json_logs: bool = True


class SourcesConfig(BaseModel):
    """Ingestion polling and source plugin list (used by syncer)."""

    model_config = ConfigDict(frozen=True)

    poll_interval_seconds: int = Field(default=300, ge=5)
    code_extensions: list[str] = Field(default_factory=lambda: list(DEFAULT_CODE_EXTENSIONS))
    max_code_bytes: int = Field(default=65536, ge=1024)
    enabled: list[SourceConfig] = Field(default_factory=list)


class ChunkingConfig(BaseModel):
    """Parent-Child token budgets for Markdown and code chunking."""

    model_config = ConfigDict(frozen=True)

    parent_target_tokens: int = Field(default=1000, ge=100)
    parent_max_tokens: int = Field(default=1600, ge=200)
    child_target_tokens: int = Field(default=320, ge=50)
    child_max_tokens: int = Field(default=450, ge=100)
    child_overlap_tokens: int = Field(default=40, ge=0)

    @model_validator(mode="after")
    def _validate_budgets(self) -> ChunkingConfig:
        if self.parent_target_tokens > self.parent_max_tokens:
            raise ValueError("parent_target_tokens must be <= parent_max_tokens")
        if self.child_target_tokens > self.child_max_tokens:
            raise ValueError("child_target_tokens must be <= child_max_tokens")
        if self.child_overlap_tokens >= self.child_target_tokens:
            raise ValueError("child_overlap_tokens must be < child_target_tokens")
        return self


class IndexerConfig(BaseModel):
    """Queue consumer and indexing pipeline settings (used by indexer)."""

    model_config = ConfigDict(frozen=True)

    worker_concurrency: int = Field(default=2, ge=1)
    poll_interval_seconds: float = Field(default=2.0, gt=0.0)
    lease_timeout_seconds: int = Field(default=600, ge=30)
    embed_batch_size: int = Field(default=64, ge=1)
    qdrant_batch_size: int = Field(default=64, ge=1)
    strip_base64_images: bool = True
    summarize_code_files: bool = True
    summary_max_code_chars: int = Field(default=12000, ge=100)
    summary_max_output_tokens: int = Field(default=400, ge=1)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)


class RetrievalConfig(BaseModel):
    """Hybrid search and parent expansion settings (used by tg-bot)."""

    model_config = ConfigDict(frozen=True)

    dense_top_k: int = Field(default=20, ge=1)
    sparse_top_k: int = Field(default=20, ge=1)
    fusion: Literal["rrf"] = "rrf"
    final_top_n: int = Field(default=5, ge=1)
    min_retrieval_score: float = Field(default=0.35, ge=0.0, le=1.0)
    reranker_enabled: bool = False
    decompose_questions: bool = True
    max_subqueries: int = Field(default=4, ge=2, le=6)
    max_context_tokens: int = Field(default=6000, ge=256)
    history_message_max_chars: int = Field(default=500, ge=1)
    rerank_document_max_chars: int = Field(default=2400, ge=1)
    query_plan_max_tokens: int = Field(default=2048, ge=1)
    query_plan_parse_retries: int = Field(default=1, ge=0)


class ThrottleConfig(BaseModel):
    """Dual per-chat/topic and per-user throttle limits."""

    model_config = ConfigDict(frozen=True)

    per_chat_cooldown_seconds: int = Field(default=120, ge=0)
    per_chat_max_per_hour: int = Field(default=10, ge=1)
    per_user_cooldown_seconds: int = Field(default=60, ge=0)
    fast_path_user_cooldown_seconds: int = Field(default=5, ge=0)
    fast_path_bypasses_throttle: bool = True


class KnowledgeBaseConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    title: str = Field(min_length=1)


class ChatBinding(BaseModel):
    model_config = ConfigDict(frozen=True)
    chat_id: int
    thread_id: int | None = Field(default=None, ge=0)
    kb_id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")


class TelegramConfig(BaseModel):
    """Telegram bot behavior, Shadow Mode, and 5-minute Passive Watcher settings."""

    model_config = ConfigDict(frozen=True)

    allowed_chat_ids: list[int] = Field(default_factory=list)
    bindings: list[ChatBinding] = Field(default_factory=list)
    shadow_mode: bool = True
    shadow_mode_affects_fast_path: bool = False
    shadow_chat_id: int | None = None
    debounce_seconds: int = Field(default=15, ge=0)
    passive_delay_seconds: int = Field(default=300, ge=0)
    watcher_poll_seconds: float = Field(default=5.0, gt=0.0)
    watcher_batch_size: int = Field(default=10, ge=1)
    judge_max_messages: int = Field(default=50, ge=1)
    active_discussion_window_seconds: int = Field(default=60, ge=0)
    min_message_chars: int = Field(default=8, ge=1)
    history_prune_interval_seconds: int = Field(default=3600, ge=1)
    question_ttl_seconds: int = Field(default=900, ge=60)
    snooze_seconds: int = Field(default=120, ge=0)
    max_snoozes: int = Field(default=1, ge=0)
    triage_min_confidence: float = Field(default=0.70, ge=0.0, le=1.0)
    max_context_messages: int = Field(default=20, ge=1)
    chat_history_retention_hours: int = Field(default=168, ge=1)
    max_answer_chars: int = Field(default=3500, ge=256, le=4096)
    throttle: ThrottleConfig = Field(default_factory=ThrottleConfig)

    def resolve_kb(self, chat_id: int, thread_id: int) -> str | None:
        if chat_id not in self.allowed_chat_ids:
            return None
        for binding in self.bindings:
            if binding.chat_id == chat_id and binding.thread_id == thread_id:
                return binding.kb_id
        for binding in self.bindings:
            if binding.chat_id == chat_id and binding.thread_id is None:
                return binding.kb_id
        return None


class AppConfig(BaseModel):
    """Complete non-secret runtime configuration parsed from config.yaml."""

    model_config = ConfigDict(frozen=True)

    knowledge_bases: list[KnowledgeBaseConfig] = Field(
        default_factory=lambda: [KnowledgeBaseConfig(id="default", title="Основная БЗ")],
        min_length=1,
    )
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    llm: RoleModelConfig
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    indexer: IndexerConfig = Field(default_factory=IndexerConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)

    @property
    def qdrant_collection_name(self) -> str:
        return self.llm.qdrant_collection_name("default")

    @model_validator(mode="after")
    def validate_kb_references(self):
        ids = [kb.id for kb in self.knowledge_bases]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate knowledge base IDs")
        sources = [(source.kb_id, source.type, source.source_id) for source in self.sources.enabled]
        if len(sources) != len(set(sources)):
            raise ValueError("Duplicate source identity; use stable source_id values")
        if any(source.kb_id not in ids for source in self.sources.enabled):
            raise ValueError("Source references unknown knowledge base")
        bindings = [(item.chat_id, item.thread_id) for item in self.telegram.bindings]
        if len(bindings) != len(set(bindings)):
            raise ValueError("Duplicate chat/topic bindings")
        if any(item.kb_id not in ids for item in self.telegram.bindings):
            raise ValueError("Binding references unknown knowledge base")
        if any(
            item.chat_id not in self.telegram.allowed_chat_ids for item in self.telegram.bindings
        ):
            raise ValueError("Bound chat is not allowlisted")
        return self


def _clean_secret(value: SecretStr | None) -> str | None:
    if value is None:
        return None
    raw = value.get_secret_value().strip()
    return raw or None


class ServiceEnvSettings(BaseSettings):
    """Environment-only secrets and runtime overrides.

    Secrets are NEVER stored in config.yaml and are resolved lazily per service
    so each container enforces the isolation matrix in docs/contracts.md Section 2.
    """

    model_config = SettingsConfigDict(
        env_file=None,
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    config_path: Path = Field(default=Path("config.yaml"), alias="CONFIG_PATH")

    # Service-scoped Postgres DSNs (generic fallback supported for local tests)
    postgres_dsn: SecretStr | None = Field(default=None, alias="POSTGRES_DSN")
    postgres_dsn_syncer: SecretStr | None = Field(default=None, alias="POSTGRES_DSN_SYNCER")
    postgres_dsn_indexer: SecretStr | None = Field(default=None, alias="POSTGRES_DSN_INDEXER")
    postgres_dsn_bot: SecretStr | None = Field(default=None, alias="POSTGRES_DSN_BOT")

    # Qdrant connection (indexer & tg-bot only)
    qdrant_url: str = Field(default="http://qdrant:6333", alias="QDRANT_URL")
    qdrant_timeout_s: float = Field(default=30.0, gt=0, alias="QDRANT_TIMEOUT_S")
    qdrant_api_key: SecretStr | None = Field(default=None, alias="QDRANT_API_KEY")

    # Telegram settings (tg-bot only)
    telegram_bot_token: SecretStr | None = Field(default=None, alias="TELEGRAM_BOT_TOKEN")
    telegram_shadow_chat_id: int | None = Field(default=None, alias="TELEGRAM_SHADOW_CHAT_ID")

    # Optional runtime logging overrides via env
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] | None = Field(
        default=None,
        alias="LOG_LEVEL",
    )
    json_logs: bool | None = Field(default=None, alias="JSON_LOGS")

    @field_validator("telegram_shadow_chat_id", "log_level", "json_logs", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def resolve_shadow_chat_id(self, config_shadow_chat_id: int | None = None) -> int | None:
        """Resolve Shadow Mode admin preview chat ID (env override > config.yaml)."""
        if self.telegram_shadow_chat_id is not None:
            return self.telegram_shadow_chat_id
        return config_shadow_chat_id

    def resolve_postgres_dsn(self, service: ServiceName) -> str:
        """Resolve the service-specific PostgreSQL DSN or fail loudly."""
        service_map: dict[ServiceName, tuple[str, SecretStr | None]] = {
            "syncer": ("POSTGRES_DSN_SYNCER", self.postgres_dsn_syncer),
            "indexer": ("POSTGRES_DSN_INDEXER", self.postgres_dsn_indexer),
            "bot": ("POSTGRES_DSN_BOT", self.postgres_dsn_bot),
        }
        env_name, scoped = service_map[service]
        dsn = _clean_secret(scoped) or _clean_secret(self.postgres_dsn)
        if not dsn:
            raise ValueError(
                f"PostgreSQL DSN is not configured for service '{service}'. "
                f"Set {env_name} (or POSTGRES_DSN)."
            )
        return dsn

    def get_qdrant_api_key(self) -> str | None:
        return _clean_secret(self.qdrant_api_key)

    def require_telegram_bot_token(self) -> str:
        token = _clean_secret(self.telegram_bot_token)
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN environment variable is required for tg-bot.")
        return token

    @staticmethod
    def resolve_env_secret(env_var_name: str, *, required: bool = True) -> str | None:
        """Read an arbitrary secret environment variable by name (e.g. api_key_env)."""
        value = os.environ.get(env_var_name, "").strip()
        if not value:
            if required:
                raise ValueError(f"Required environment variable '{env_var_name}' is not set.")
            return None
        return value


class LoadedConfig(BaseModel):
    """Combined validated config.yaml + environment settings handle."""

    model_config = ConfigDict(frozen=True)

    app: AppConfig
    env: ServiceEnvSettings

    @property
    def qdrant_collection_name(self) -> str:
        return self.app.qdrant_collection_name

    def resolve_postgres_dsn(self, service: ServiceName) -> str:
        return self.env.resolve_postgres_dsn(service)

    def resolve_shadow_chat_id(self) -> int | None:
        """Resolve effective Shadow Mode preview chat ID (env override > config.yaml)."""
        return self.env.resolve_shadow_chat_id(self.app.telegram.shadow_chat_id)


def load_app_config(
    config_path: str | Path,
    *,
    env_overrides: ServiceEnvSettings | None = None,
) -> AppConfig:
    """Load and validate config.yaml into an immutable AppConfig."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw_data = yaml.safe_load(fh)

    if not isinstance(raw_data, dict):
        raise ValueError(f"Configuration file {path} must contain a YAML mapping at top level.")

    if env_overrides is not None:
        updated_data = dict(raw_data)
        runtime_raw = dict(updated_data.get("runtime") or {})
        if env_overrides.log_level is not None:
            runtime_raw["log_level"] = env_overrides.log_level
        if env_overrides.json_logs is not None:
            runtime_raw["json_logs"] = env_overrides.json_logs
        updated_data["runtime"] = runtime_raw

        if env_overrides.telegram_shadow_chat_id is not None:
            telegram_raw = dict(updated_data.get("telegram") or {})
            telegram_raw["shadow_chat_id"] = env_overrides.telegram_shadow_chat_id
            updated_data["telegram"] = telegram_raw

        raw_data = updated_data

    return AppConfig.model_validate(raw_data)


def load_config(
    config_path: str | Path | None = None,
    *,
    env: ServiceEnvSettings | None = None,
) -> LoadedConfig:
    """Load config.yaml together with environment secret settings."""
    env_settings = env if env is not None else ServiceEnvSettings()
    resolved_path = Path(config_path) if config_path is not None else env_settings.config_path
    app_cfg = load_app_config(resolved_path, env_overrides=env_settings)
    return LoadedConfig(app=app_cfg, env=env_settings)
