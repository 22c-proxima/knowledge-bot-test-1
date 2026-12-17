# Architecture Decision Log (`knowledge-bot`)

Historical decision log. Current runtime behavior and limitations are summarized in [current-state.md](current-state.md); later ADRs refine earlier decisions.

---

## ADR-001: PostgreSQL Claim-Check & `FOR UPDATE SKIP LOCKED` Queue Instead of Redis/Celery

- **Status:** Accepted (v0.1)
- **Context:** The system has three decoupled services (`syncer`, `indexer`, `tg-bot`) ingesting ~200 large Google Docs (~30 pages each) plus 3–5 KB source code files. We need durable asynchronous handoff between `syncer` and `indexer`, deduplication of rapid document edits, crash recovery, and zero-trust secret isolation (so `indexer` and `tg-bot` never hold source credentials).
- **Decision:** Use PostgreSQL 19 as both the Claim-Check payload store (`source_documents`) and the durable job queue (`index_jobs`) with `SELECT ... FOR UPDATE SKIP LOCKED`, a partial unique index `uq_index_jobs_pending_doc` on `(doc_id) WHERE status = 'pending'` for edit coalescing, and lease-timeout recovery (`locked_at < NOW() - lease_timeout`). Do NOT introduce Redis, RabbitMQ, or Celery.
- **Consequences:**
  - *Pros:* Minimal operational footprint (only Postgres + Qdrant); transactional consistency between writing `source_documents` and enqueueing `index_jobs`; native edit coalescing without race conditions; simple SQL observability.
  - *Cons:* Polling-based worker latency (1–2 seconds), which is completely acceptable for a knowledge-base indexing pipeline.

---

## ADR-002: Atomic Versioned Qdrant Upsert with Postgres `indexed_version` Commit Point

- **Status:** Accepted (v0.1)
- **Context:** Naive re-indexing (`delete old vectors -> insert new vectors`) leaves a document missing from search while embeddings are computed (seconds per 30-page Google Doc) or permanently missing if the worker crashes mid-job.
- **Decision:** Every document edit increments `source_documents.sync_version`. The `indexer` writes new `doc_sections` and upserts new Qdrant points tagged with `doc_version = sync_version` **before** deleting any previous version. Only after Qdrant confirms `wait=True` does `indexer` advance `source_documents.indexed_version = doc_version` (the atomic commit point), followed by deleting older Qdrant points and `doc_sections` where `doc_version < indexed_version`. On reads, `tg-bot` joins Qdrant hits against `doc_sections` filtered by `doc_sections.doc_version = source_documents.indexed_version AND NOT is_deleted`.
- **Consequences:**
  - *Pros:* Zero search downtime during re-indexing; crash-safe idempotent retries; read-side immunity to duplicate/half-written versions during the brief overlap window.
  - *Cons:* Temporary 2× vector storage for a single document during its re-indexing window (negligible for ~200 docs).

---

## ADR-003: Parent-Child Structure-Aware Chunking, Base64 Stripping & Code Summarization

- **Status:** Accepted (v0.1)
- **Context:** 30-page Google Docs exported to Markdown often contain embedded `data:image/...;base64,...` blobs that explode token counts and pollute embeddings. Meanwhile, fixed-size text splitting breaks Markdown sections and code blocks, and raw source code (3–5 KB) often scores poorly against natural-language user questions in Telegram.
- **Decision:**
  1. Strip base64 inline images in `indexer`, replacing them with `[image omitted]`.
  2. Split Markdown along heading hierarchy (`#`–`####`) into Parent sections (~1000 tokens) stored in Postgres `doc_sections` with `heading_path` breadcrumbs, and Child chunks (~320 tokens) indexed in Qdrant with prepended `[Title | Breadcrumb]`. At query time, retrieve via Child chunks (dense + sparse BM25 RRF) and pass full Parent sections to `ANSWER_MODEL`.
  3. For `doc_kind = 'code'` files, generate a concise natural-language summary via `TRIAGE_MODEL` (purpose, symbols, behavior, config) and index it as `chunk_index = 0` (`is_code_summary = True`) alongside code chunks.
- **Consequences:**
  - *Pros:* High precision matching on child chunks + rich coherent context from parents; accurate section breadcrumbs and deep links in Telegram answers; natural-language queries find relevant code files reliably.
  - *Cons:* Extra `TRIAGE_MODEL` call per modified code file during indexing; visual diagrams inside Google Docs are omitted in v0.1 unless a Vision-LLM stage is explicitly approved later.

---

## ADR-004: Role-Based LLM & Embedding Routing (Cloud ↔ Ollama) with Embedding-Bound Qdrant Collections

- **Status:** Accepted (v0.1)
- **Context:** The deployment must seamlessly switch between commercial OpenAI-compatible APIs (e.g., OpenAI/OpenRouter) and local self-hosted Ollama without code changes, while preventing silent vector-space corruption when switching embedding models (different dimensions or spaces) and avoiding Ollama's default 2048–4096 token context truncation.
- **Decision:**
  1. Define four explicit roles in `config.yaml` (`embedding`, `triage`, `answer`, optional `reranker`) via `RoleModelConfig`, all accessed through OpenAI-compatible `/v1` clients.
  2. Support explicit `num_ctx` in `ModelEndpointConfig`, passed via `extra_body={"options": {"num_ctx": ...}}` when `provider == "ollama"`.
  3. Derive the Qdrant collection name deterministically from the embedding model and dimension (`kb_{embedding_slug}_d{dimensions}`).
- **Consequences:**
  - *Pros:* Cheap/fast models handle triage, 5-min judging, and code summaries while a stronger model handles final answers; switching to local Ollama is a pure config/profile switch; changing embedding models automatically isolates vectors in a new collection (avoiding dimension mismatch or mixed-space search bugs).
  - *Cons:* Switching embedding models requires triggering a re-index into the new collection.

---

## ADR-005: Passive 5-Minute Delayed Watcher with Retrieval-First Filter, Dual Throttling & Shadow Mode

- **Status:** Accepted (v0.1)
- **Context:** In active team Telegram chats (including Forum Topics), an over-eager bot that replies immediately to every message is disruptive, expensive in LLM tokens, and often interrupts colleagues who are already typing an answer.
- **Decision:** Separate Telegram interaction into two paths:
  - **Fast Path** (`@mention` or reply to bot): Immediate hybrid RAG answer.
  - **Passive Watcher** (all other messages in `allowed_chat_ids`, isolated by `(chat_id, thread_id)`):
    1. **Debouncer (`15s`)**: Merge rapid consecutive messages from the same user in the same topic.
    2. **Retrieval-First Filter**: Run hybrid Qdrant search before any LLM call; discard messages below `min_retrieval_score` without a chat-completion call; query embeddings may still consume quota.
    3. **Triage LLM (`TRIAGE_MODEL`)**: Verify the message is a KB-relevant question not addressed strictly to a specific teammate.
    4. **5-Minute Human-First Wait & Judge (`300s`)**: Wait 5 minutes, then inspect subsequent topic messages via `JudgeResult`; skip if a human already answered or resolved it.
    5. **Dual Throttling**: Enforce per-chat/topic cooldown + hourly cap AND per-user cooldown via `throttle_state`.
    6. **Safe Rollout (`shadow_mode: true` by default)**: Log passive answers to `audit_log` without posting to the chat until quality is validated; fail-closed on empty `allowed_chat_ids`; handle deleted trigger messages gracefully without posting orphan replies.
- **Consequences:**
  - *Pros:* Respects human-first team dynamics; drastically reduces LLM spend via retrieval-first gating; safe zero-risk evaluation in production chats via Shadow Mode; full Forum Topic support.
  - *Cons:* Introduces a PostgreSQL-backed state machine (`pending_questions` + `chat_messages` + `throttle_state`), which also provides crash-resilient timer persistence across bot restarts.

---

## ADR-006: Checkpoint #1 User Decisions — Dual GDrive Auth, Pure-Python Sparse BM25, Least-Privilege Postgres Roles & Base64 Stripping

- **Status:** Accepted (v0.1.1 — User-approved at Checkpoint #1)
- **Context:** Four product/security/dependency trade-offs were presented to the user at Checkpoint #1 prior to Phase 1 implementation: handling of embedded Google Docs images, sparse BM25 vector generation dependencies, Google Drive authentication mechanism, and PostgreSQL role isolation.
- **Decision:**
  1. **Google Docs images (MVP):** Strip inline base64 images (`[image omitted]`) as designed in ADR-003; defer optional Vision-LLM diagram captioning to a future milestone.
  2. **Sparse BM25 vectors:** Use a lightweight deterministic pure-Python tokenizer (RU/EN + code identifier splitting on `_`, `-`, `/`, `.`, `camelCase`/`PascalCase`) with hashed term frequencies + Qdrant server-side `Modifier.IDF` (`src/shared/qdrant_schema.py`). Do NOT pull `fastembed` or heavyweight ML runtimes into `indexer` or `tg-bot`.
  3. **Google Drive authentication in `syncer`:** Support **both** modes via `GDriveSourceConfig.auth_mode`:
     - `service_account` (`GOOGLE_SERVICE_ACCOUNT_JSON` path or inline JSON), and
     - `oauth2` (`GOOGLE_OAUTH2_TOKEN_JSON` authorized-user JSON with `client_id`, `client_secret`, `refresh_token`).
  4. **PostgreSQL least-privilege roles:** Provision three dedicated login roles immediately in v1 (`syncer_role`, `indexer_role`, `bot_role`) with explicit table- and column-level `GRANT`s (including column-restricted `UPDATE (indexed_version, updated_at)` on `source_documents` for `indexer_role`, strictly read-only `SELECT` on `source_documents`/`doc_sections` and append-only `SELECT, INSERT` on `audit_log` for `bot_role`). Accordingly, `syncer` owns setting `source_documents.is_deleted = TRUE` prior to enqueueing `delete` jobs so `indexer_role` never needs write permission on `is_deleted`.
- **Consequences:**
  - *Pros:* Small, fast container images with zero local ML bloat; works in both strict Google Workspace environments (OAuth2 user token) and automated server deployments (Service Account); database-enforced defense-in-depth preventing `tg-bot` or `indexer` bugs from corrupting source documents or audit trails.
  - *Cons:* Slightly more bootstrap SQL/env configuration (3 role DSNs/passwords instead of 1); `syncer` implements two credential loader branches.

---

## ADR-007: Contract v0.2 Evolution — Decoupling Retrieval-First Gating from RRF Rank Scores, Opt-In `dimensions` Param & Canonical Queue/Search DTOs

- **Status:** Accepted (v0.2 — Phase 1 Review)
- **Context:** During Phase 1 implementation, `coder-core` surfaced four real API/contract friction points before Phase 2 parallel build:
  1. Qdrant `Fusion.RRF` produces rank-based scores (`1 / (rank + k)`), not absolute semantic similarity — comparing `min_retrieval_score: 0.35` against RRF would either admit irrelevant chat chatter or drop valid matches.
  2. Sending `dimensions=` in `client.embeddings.create()` causes HTTP 400 on Ollama and several OpenAI-compatible servers, even though `embedding.dimensions` is required locally to size Qdrant collections.
  3. Postgres role password env names differed between `docs/contracts.md` (`*_DB_PASSWORD`) and `compose.yaml` (`POSTGRES_*_PASSWORD`).
  4. `IndexJob` (shared by `syncer` and `indexer`) and `SearchHit` lived inside helper modules instead of `src/shared/contracts.py`.
- **Decision:** Evolve contracts to **v0.2**:
  1. **Absolute Score Gating (`HybridSearchResult`):** `hybrid_search` executes a single `query_batch_points` RPC (1 RTT) combining Query 0 (Hybrid Dense+Sparse `Fusion.RRF` for ranking) and Query 1 (Top-1 Dense Cosine with `with_payload=False` for `top_dense_score`), returning `HybridSearchResult(hits, top_dense_score, top_rrf_score)`. The Passive Retrieval-First filter gates on `top_dense_score >= retrieval.min_retrieval_score` (or `top_reranker_score` when `reranker_enabled: true`) — NEVER on RRF rank scores.
  2. **Opt-in `dimensions` HTTP parameter:** Add `ModelEndpointConfig.send_dimensions_param: bool = False`. `LLMClient.embed_texts()` passes `dimensions=` only when explicitly opted in (e.g., OpenAI Matryoshka truncation), while always validating returned vector length against `embedding.dimensions`.
  3. **Canonical PG role env vars:** Standardize on `POSTGRES_SYNCER_PASSWORD`, `POSTGRES_INDEXER_PASSWORD`, `POSTGRES_BOT_PASSWORD` matching `postgres:19-alpine` conventions.
  4. **Canonical cross-service DTOs:** Promote `IndexJob`, `SearchHit`, and `HybridSearchResult` into `src/shared/contracts.py` (re-exported from `shared`, `shared.db`, and `shared.qdrant_schema`).
- **Consequences:**
  - *Pros:* Passive Retrieval-First gating is mathematically sound and invariant to RRF `k`; Ollama & Cloud embeddings work cleanly with zero HTTP 400 surprises; `coder-ingestion` and `coder-bot` have locked, unambiguous v0.2 contracts for parallel Phase 2 execution.
  - *Cons:* Requires a small targeted sync in `coder-core` (`shared/db.py`, `shared/llm.py`, `shared/qdrant_schema.py`, `config.example.yaml`) before launching Phase 2.

---

## ADR-008: Contract v1.0 Consolidation — Crash-Resilient Snooze/TTL, Shadow Admin Chat, Batch Tuning & Cross-Service Edge-Case Hardening

- **Status:** Accepted (v1.0 — Phase 3 Cross-Review)
- **Context:** Full cross-review of `syncer`, `indexer`, and `tg-bot` confirmed strong service isolation, exact PostgreSQL `GRANT` compliance, and sound RAG/watcher logic, while identifying two cross-service race/staleness edge cases and six ergonomic contract extensions from `coder-ingestion` and `coder-bot`.
- **Decision:** Lock contracts at **`v1.0`**:
  1. **Delete-vs-Revive Race Protection (`syncer` ↔ `indexer`):** `source_documents.is_deleted` is the sole source of truth for deletion. If a `DELETE` job is claimed after a concurrent revival (`is_deleted = FALSE`), `indexer` MUST NOT delete the revived document; `commit_deleted_version` guards with `WHERE doc_id = %s AND is_deleted = TRUE`.
  2. **Partial Re-Index Freshness at T+5m (`indexer` ↔ `tg-bot`):** When `PassiveWatcher` re-fetches `retrieved_section_ids` at T+5m, it refreshes retrieval via `rag.retrieve()` whenever **any** saved section became inactive (`len(active_contexts) < len(unique_saved_ids)`), not only when zero sections remain.
  3. **DB-Persisted Snooze & TTL (`pending_questions`):** Add `expires_at TIMESTAMPTZ` and `snooze_count INTEGER NOT NULL DEFAULT 0` to `pending_questions`, `actively_discussed: bool = False` to `JudgeResult`, and `question_ttl_seconds`, `snooze_seconds`, `max_snoozes` to `TelegramConfig` so snoozing and expiry survive container restarts cleanly.
  4. **Shadow Admin Chat & Fast-Path Anti-Flood:** Add `shadow_chat_id: int | None = None` (`TELEGRAM_SHADOW_CHAT_ID` env override) to `TelegramConfig` and `fast_path_user_cooldown_seconds: int = 5` to `ThrottleConfig`.
  5. **Ingestion & Indexing Config Tuning:** Add `ignore_patterns` & `max_markdown_bytes` to `LocalMarkdownSourceConfig`, and `embed_batch_size` / `qdrant_batch_size` to `IndexerConfig` (essential for VRAM-constrained local Ollama setups).
- **Consequences:**
  - *Pros:* Zero stale-section answers after mid-wait re-indexing; zero silent loss of revived documents; crash-resilient watcher snooze/TTL; clean `mypy --strict` across all packages; production-ready `v1.0` contract baseline.
  - *Cons:* Requires a small coordinated patch pass across `coder-core`, `coder-ingestion`, and `coder-bot` prior to Phase 4 integration testing.

---

## ADR-009: Runtime Documentation, Packaged Prompts and Bounded Compound Retrieval

- **Status:** Implemented for the local PoC; not a production-readiness claim.
- **Context:** Forum topic roots were mistaken for replies to the bot; answers were overly
  argumentative; a compound Titan/Moon question lacked one side of the comparison.
- **Decision:** Exclude topic-root/service replies from implicit direct triggers; retain explicit
  mentions. Package per-service Markdown prompts. Apply the relevance gate to direct requests.
  Plan up to four subqueries for relevant compound questions, batch their embeddings, merge parents
  fairly and retain fallback retrieval. Keep the 0.35/0.70 thresholds and five-minute wait.
- **Operations:** The root README and module READMEs describe current commands. Source defaults live
  in config.example.yaml, not copied YAML blocks in documentation. Document known Qdrant credential,
  document ACL and reindex gaps rather than claiming that the original security goals are enforced.
- **Consequences:** Extra planning calls for compound questions and model-dependent style remain.
  `.devcontainer/post_create.sh` centralizes Freehand setup and `make install`; the latter currently
  updated apt packages, not Python dependencies at that point (superseded by ADR-010). Code/original prompts/docs are MIT; Wikipedia data
  keeps its own CC BY-SA 4.0 terms. See [licensing.md](licensing.md).

---

## ADR-010: Repeatable make install and Local Configuration Bootstrap

- **Status:** Implemented.
- **Decision:** `make install` creates only missing `.env` and `config.yaml` from templates,
  explains required fields and syncs bot/syncer/indexer/dev with `uv sync --locked --all-extras`.
  Existing configs are not rewritten and secret values are not printed. If uv is absent,
  it is installed into an isolated user-cache venv without sudo or changes to system Python.
- **Consequences:** `post_create.sh` performs this preparation after Freehand setup. Template
  values still need manual configuration; file presence does not validate API keys.
  The former apt update/upgrade step is now the explicit `make system-update` target.
