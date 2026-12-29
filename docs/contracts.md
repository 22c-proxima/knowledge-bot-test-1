# Knowledge-Bot — System Contracts

- **Contract Version:** `v1.0`
- **Scope:** original cross-service schema/behavior baseline; implementation additions are in Section 7.
- **Status:** v1.0 baseline with current implementation addenda; not a production-readiness certification.

> **Maintenance:** keep code, tests and documentation in sync. Executable schemas live in `migrations/` and `src/shared/contracts.py`. Current PoC limitations are documented in [current-state.md](current-state.md); newer behavior is covered by [prompts.md](prompts.md) and Section 7 below.

---

## 1. Tech Baseline & Monorepo Layout

All services MUST adhere to the late-2026 baseline below. Legacy/EOL runtimes and deprecated Compose syntax are forbidden.

| Layer | Requirement | Notes |
| --- | --- | --- |
| Python | `3.15` (`python:3.15-slim`, `requires-python = ">=3.15"`) | Managed exclusively via `uv` (`uv.lock` committed) |
| Docker Compose | Compose Specification / Docker Compose v5 (`compose.yaml`) | **NO** top-level `version:` key; use `name: knowledge-bot`, `profiles:`, `depends_on: {condition: service_healthy}`, `deploy.resources` |
| PostgreSQL | `postgres:19-alpine` | PG 18+ volume mount at `/var/lib/postgresql` (NOT legacy `/var/lib/postgresql/data`) |
| Qdrant | `qdrant/qdrant:v1.20.3` | Python SDK `qdrant-client>=1.20.0` (Query API + `Modifier.IDF` sparse) |
| Telegram | `aiogram>=3.34.0` | Async updates, HTML parse mode, Forum Topics (`message_thread_id`) |
| Validation & Config | `pydantic>=2.14.0`, `pydantic-settings>=2.8`, `pyyaml>=6.0` | Strict typed models & env overrides |
| DB Driver | `psycopg[binary,pool]>=3.2.0` | Async connection pool (`AsyncConnectionPool`), native PG19 support |
| LLM / Embeddings | `openai>=1.70` | OpenAI-compatible async client for both Cloud APIs and Ollama (`/v1`) |
| Google Drive | `google-api-python-client`, `google-auth` | Installed/used **only** in `syncer` |

### Target Repository Structure

```text
/workspaces/knowledge-bot/
├── compose.yaml
├── config.example.yaml          # Versioned non-secret defaults
├── config.yaml                  # Local, Git-ignored runtime settings
├── .env.example                 # Secret placeholders only
├── pyproject.toml               # uv workspace or unified package with optional extras per service
├── migrations/
│   └── 001_initial_schema.sql
├── docs/
│   ├── contracts.md             # THIS FILE (Architect-owned)
│   └── decisions.md             # ADR log (Architect-owned)
├── src/
│   ├── shared/
│   │   ├── contracts.py         # Shared Pydantic models & Protocols (Architect-owned)
│   │   ├── config.py            # YAML + env loader
│   │   ├── db.py                # psycopg AsyncConnectionPool helper
│   │   ├── llm.py               # Role-based OpenAI/Ollama client factory
│   │   └── qdrant_schema.py     # Collection naming, sparse tokenizer, payload helpers
│   ├── syncer/                  # Service 1: KnowledgeSource ingestion -> Postgres
│   ├── indexer/                 # Service 2: Queue consumer -> Chunking -> Qdrant + doc_sections
│   └── tg_bot/                  # Service 3: Read-only RAG + Fast Path + 5-min Passive Watcher
└── tests/
```

---

## 2. Service & Secret Isolation Matrix

The system is split into 3 decoupled Python services (`syncer`, `indexer`, `tg-bot`) plus 2 data stores (`postgres`, `qdrant`) and an optional `ollama` profile (`profiles: ["local-llm"]`). Services NEVER call each other over HTTP; all coordination happens via PostgreSQL and Qdrant.

| Service | Secrets / Credentials Mounted | Postgres Access | Qdrant Access | External Network Egress |
| --- | --- | --- | --- | --- |
| `postgres` | `POSTGRES_PASSWORD`, per-service role passwords | Owner | None | None (internal network only) |
| `qdrant` | `QDRANT_API_KEY` (optional internal key) | None | Owner | None (internal network only) |
| `syncer` | `POSTGRES_DSN_SYNCER` (`syncer_role`), **Google Drive credentials** (`service_account` JSON *or* `oauth2` authorized-user JSON with `refresh_token`), future crawler tokens | **RW:** `source_documents` (`SELECT, INSERT, UPDATE`), `index_jobs` (`SELECT, INSERT, UPDATE`). **NO access** to `doc_sections` or bot tables | **None** | Google Drive API / source hosts only |
| `indexer` | `POSTGRES_DSN_INDEXER` (`indexer_role`), `QDRANT_API_KEY`, `EMBEDDING_API_KEY`, `TRIAGE_API_KEY` (for code summaries) | **R:** `source_documents` (+ column-level `UPDATE (indexed_version, updated_at)`); **RW:** `doc_sections`, `index_jobs`. **NO access** to bot tables | **RW:** create collection, upsert/delete points | Embedding + Summary LLM endpoints (or local `ollama`) |
| `tg-bot` | `POSTGRES_DSN_BOT` (`bot_role`), `QDRANT_API_KEY`, **`TELEGRAM_BOT_TOKEN`**, `EMBEDDING_API_KEY`, `TRIAGE_API_KEY`, `ANSWER_API_KEY`, `RERANKER_API_KEY` | **R ONLY:** `source_documents`, `doc_sections`; **RW:** `chat_messages`, `pending_questions`, `throttle_state`; **Append-only (`SELECT, INSERT`):** `audit_log`. **NO access** to `index_jobs` | **Application reads only:** `query_points` / `query_batch_points`; API key currently shared with indexer | Telegram Bot API + LLM/Embedding endpoints (or local `ollama`) |
| `ollama` *(optional profile)* | None | None | None | Model pull only (optional) |

> **Implementation gap:** PostgreSQL grants are enforced; a separate read-only Qdrant credential is not configured. The egress column describes intended calls, not a domain firewall.

### Target Security Invariants
1. `tg-bot` MUST NEVER hold Google Drive credentials, filesystem mounts to raw source folders, or write privileges to `source_documents`, `doc_sections`, or Qdrant.
2. `syncer` MUST NEVER hold Telegram tokens or LLM API keys.
3. `indexer` MUST NEVER hold Telegram tokens or Google Drive credentials.

---

## 3. PostgreSQL Schema DDL & Queue Contract

Target engine: **PostgreSQL 19** (`postgres:19-alpine`, data volume mounted at `/var/lib/postgresql`).

### 3.1 Schema DDL (`migrations/001_initial_schema.sql`)

```sql
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Claim-Check store for raw normalized source documents
CREATE TABLE source_documents (
    doc_id             TEXT PRIMARY KEY,              -- deterministic: "{source_type}:{external_id}"
    source_type        TEXT NOT NULL
                       CHECK (source_type IN ('gdrive', 'local_md', 'web')),
    external_id        TEXT NOT NULL,
    title              TEXT NOT NULL,
    source_url         TEXT,
    mime_type          TEXT NOT NULL DEFAULT 'text/markdown',
    doc_kind           TEXT NOT NULL
                       CHECK (doc_kind IN ('markdown', 'code')),
    language           TEXT,                          -- e.g. 'python', 'typescript', NULL for markdown
    folder_path        TEXT NOT NULL DEFAULT '',
    content_hash       TEXT NOT NULL,                 -- sha256 hex of normalized raw_content
    raw_content        TEXT NOT NULL,
    source_modified_at TIMESTAMPTZ,
    sync_version       BIGINT NOT NULL DEFAULT 1,
    indexed_version    BIGINT NOT NULL DEFAULT 0,
    is_deleted         BOOLEAN NOT NULL DEFAULT FALSE,
    metadata           JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_source_documents_ext UNIQUE (source_type, external_id)
);

CREATE INDEX idx_source_documents_active ON source_documents (source_type, is_deleted);
CREATE INDEX idx_source_documents_updated ON source_documents (updated_at DESC);

-- 2. Parent sections for Parent-Child RAG (versioned per doc_version)
CREATE TABLE doc_sections (
    section_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id         TEXT NOT NULL REFERENCES source_documents(doc_id) ON DELETE CASCADE,
    doc_version    BIGINT NOT NULL,
    section_order  INTEGER NOT NULL,
    heading_path   TEXT[] NOT NULL DEFAULT '{}',      -- e.g. {'Architecture','Auth','OAuth2'}
    heading_anchor TEXT,                              -- e.g. GDoc headingId or MD slug
    section_url    TEXT,                              -- deep link to section if constructible
    content        TEXT NOT NULL,                     -- cleaned parent markdown/code content
    code_summary   TEXT,                              -- LLM-generated summary for doc_kind='code'
    token_count    INTEGER NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_doc_sections_order UNIQUE (doc_id, doc_version, section_order)
);

CREATE INDEX idx_doc_sections_doc_ver ON doc_sections (doc_id, doc_version);

-- 3. Durable indexing queue (FOR UPDATE SKIP LOCKED)
CREATE TABLE index_jobs (
    job_id         BIGSERIAL PRIMARY KEY,
    doc_id         TEXT NOT NULL REFERENCES source_documents(doc_id) ON DELETE CASCADE,
    job_type       TEXT NOT NULL CHECK (job_type IN ('upsert', 'delete')),
    target_version BIGINT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'pending'
                   CHECK (status IN ('pending', 'processing', 'done', 'failed')),
    attempts       INTEGER NOT NULL DEFAULT 0,
    max_attempts   INTEGER NOT NULL DEFAULT 5,
    run_after      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    locked_at      TIMESTAMPTZ,
    locked_by      TEXT,
    last_error     TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- At most one pending job per doc_id (coalesces rapid edits)
CREATE UNIQUE INDEX uq_index_jobs_pending_doc
    ON index_jobs (doc_id)
    WHERE status = 'pending';

CREATE INDEX idx_index_jobs_claimable
    ON index_jobs (status, run_after, created_at)
    WHERE status IN ('pending', 'processing');

-- 4. Sliding window of recent Telegram messages (Topics-aware)
CREATE TABLE chat_messages (
    id                  BIGSERIAL PRIMARY KEY,
    chat_id             BIGINT NOT NULL,
    thread_id           BIGINT NOT NULL DEFAULT 0,    -- 0 when message_thread_id IS NULL
    message_id          BIGINT NOT NULL,
    reply_to_message_id BIGINT,
    user_id             BIGINT,
    username            TEXT,
    is_bot              BOOLEAN NOT NULL DEFAULT FALSE,
    text                TEXT NOT NULL,
    is_deleted          BOOLEAN NOT NULL DEFAULT FALSE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_chat_messages_msg UNIQUE (chat_id, message_id)
);

CREATE INDEX idx_chat_messages_window
    ON chat_messages (chat_id, thread_id, created_at DESC);

-- 5. Passive 5-minute Delayed Watcher queue & state machine
CREATE TABLE pending_questions (
    id                    BIGSERIAL PRIMARY KEY,
    chat_id               BIGINT NOT NULL,
    thread_id             BIGINT NOT NULL DEFAULT 0,
    trigger_message_id    BIGINT NOT NULL,
    merged_message_ids    BIGINT[] NOT NULL DEFAULT '{}',
    user_id               BIGINT NOT NULL,
    question_text         TEXT NOT NULL,
    status                TEXT NOT NULL DEFAULT 'debouncing'
                          CHECK (status IN (
                              'debouncing',
                              'waiting_human',
                              'judging',
                              'answered',
                              'shadow_logged',
                              'resolved_by_human',
                              'skipped',
                              'deleted',
                              'expired'
                          )),
    top_retrieval_score   REAL,
    retrieved_section_ids UUID[] NOT NULL DEFAULT '{}',
    triage_confidence     REAL,
    triage_reason         TEXT,
    debounce_until        TIMESTAMPTZ NOT NULL,
    due_at                TIMESTAMPTZ NOT NULL,
    expires_at            TIMESTAMPTZ,
    snooze_count          INTEGER NOT NULL DEFAULT 0,
    locked_at             TIMESTAMPTZ,
    resolved_at           TIMESTAMPTZ,
    bot_reply_message_id  BIGINT,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_pending_questions_trigger UNIQUE (chat_id, trigger_message_id)
);

CREATE INDEX idx_pending_questions_debounce
    ON pending_questions (chat_id, thread_id, user_id, debounce_until)
    WHERE status = 'debouncing';

CREATE INDEX idx_pending_questions_due
    ON pending_questions (status, due_at)
    WHERE status IN ('debouncing', 'waiting_human', 'judging');

-- 6. Dual throttling state (per-chat/topic AND per-user-in-chat scopes)
CREATE TABLE throttle_state (
    scope_key       TEXT PRIMARY KEY,                 -- e.g. 'chat:-100123:thread:0' or 'user:42:chat:-100123'
    last_reply_at   TIMESTAMPTZ,
    window_start_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    window_count    INTEGER NOT NULL DEFAULT 0,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 7. Observability, Shadow Mode & decision audit log
CREATE TABLE audit_log (
    id                 BIGSERIAL PRIMARY KEY,
    event_type         TEXT NOT NULL CHECK (event_type IN (
                           'fast_path_answer',
                           'passive_answer',
                           'shadow_answer',
                           'triage_skip',
                           'judge_skip',
                           'throttled',
                           'deleted_before_reply',
                           'error'
                       )),
    chat_id            BIGINT,
    thread_id          BIGINT NOT NULL DEFAULT 0,
    trigger_message_id BIGINT,
    question_text      TEXT,
    answer_html        TEXT,
    cited_doc_ids      TEXT[] NOT NULL DEFAULT '{}',
    cited_section_ids  UUID[] NOT NULL DEFAULT '{}',
    scores             JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_usage        JSONB NOT NULL DEFAULT '{}'::jsonb,
    latency_ms         INTEGER,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_audit_log_created ON audit_log (created_at DESC);
CREATE INDEX idx_audit_log_chat ON audit_log (chat_id, created_at DESC);
```

### 3.2 Queue Enqueue, Deduplication & Claiming Contract (`index_jobs`)

1. **Enqueue & Dedup (`syncer`):**
   When `syncer` detects a changed document (`new.content_hash != existing.content_hash` or metadata/URL changed) or deletion:
   - Inside one transaction:
     1. Upsert `source_documents`, incrementing `sync_version = source_documents.sync_version + 1` (or setting `is_deleted = TRUE, sync_version = sync_version + 1`).
     2. Coalesce into `index_jobs`:
        ```sql
        INSERT INTO index_jobs (doc_id, job_type, target_version, status, run_after)
        VALUES ($1, $2, $3, 'pending', NOW())
        ON CONFLICT (doc_id) WHERE status = 'pending'
        DO UPDATE SET
            job_type       = EXCLUDED.job_type,
            target_version = GREATEST(index_jobs.target_version, EXCLUDED.target_version),
            run_after      = NOW(),
            updated_at     = NOW();
        ```
   - Unchanged documents (`content_hash`, `title`, `source_url`, `folder_path`, `is_deleted` all identical) MUST NOT increment `sync_version` or enqueue a job.

2. **Claiming & Stale-Lock Recovery (`indexer`):**
   Workers claim one job atomically using `FOR UPDATE SKIP LOCKED`, automatically reclaiming crashed workers' leases older than `lease_timeout_seconds` (default `600s`):
   ```sql
   WITH candidate AS (
       SELECT job_id
       FROM index_jobs
       WHERE (status = 'pending' AND run_after <= NOW())
          OR (status = 'processing' AND locked_at < NOW() - ($2 * INTERVAL '1 second'))
       ORDER BY created_at ASC
       FOR UPDATE SKIP LOCKED
       LIMIT 1
   )
   UPDATE index_jobs j
   SET status     = 'processing',
       locked_at  = NOW(),
       locked_by  = $1,
       attempts   = j.attempts + 1,
       updated_at = NOW()
   FROM candidate c
   WHERE j.job_id = c.job_id
   RETURNING j.*;
   ```
3. **Retry & Dead-Letter Policy (`indexer`):**
   - On transient error and `attempts < max_attempts`: set `status = 'pending'`, `locked_at = NULL`, `run_after = NOW() + (30 * POWER(2, attempts - 1)) * INTERVAL '1 second'`, `last_error = $err`.
   - On `attempts >= max_attempts`: set `status = 'failed'`, `locked_at = NULL`, `last_error = $err`.
   - Note: Because `uq_index_jobs_pending_doc` only applies to `status = 'pending'`, if a new `pending` job was inserted while a previous job was `processing`, failing/retrying MUST handle potential conflict on `(doc_id) WHERE status = 'pending'` by discarding the older retry (the newer `pending` job already carries a higher `target_version`).

### 3.3 Least-Privilege PostgreSQL Roles & Grants Contract

All 3 application services MUST connect using dedicated non-superuser PostgreSQL roles provisioned during DB bootstrap (`/docker-entrypoint-initdb.d/002_roles_and_grants.sh` using passwords from `POSTGRES_SYNCER_PASSWORD`, `POSTGRES_INDEXER_PASSWORD`, `POSTGRES_BOT_PASSWORD`). Migrations themselves run as the DB owner (`POSTGRES_USER`).

```sql
-- Reference grant matrix (passwords injected via env at init time)
-- CREATE ROLE syncer_role  LOGIN PASSWORD '...';
-- CREATE ROLE indexer_role LOGIN PASSWORD '...';
-- CREATE ROLE bot_role     LOGIN PASSWORD '...';

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO syncer_role, indexer_role, bot_role;

-- 1. syncer_role: owns ingestion into source_documents & enqueueing index_jobs
GRANT SELECT, INSERT, UPDATE ON TABLE source_documents TO syncer_role;
GRANT SELECT, INSERT, UPDATE ON TABLE index_jobs TO syncer_role;
GRANT USAGE, SELECT ON SEQUENCE index_jobs_job_id_seq TO syncer_role;

-- 2. indexer_role: reads source_documents, updates ONLY indexed_version/updated_at,
--    manages doc_sections and index_jobs lifecycle
GRANT SELECT ON TABLE source_documents TO indexer_role;
GRANT UPDATE (indexed_version, updated_at) ON TABLE source_documents TO indexer_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE doc_sections TO indexer_role;
GRANT SELECT, UPDATE, DELETE ON TABLE index_jobs TO indexer_role;

-- 3. bot_role: strictly READ-ONLY on knowledge tables; RW on bot state; append-only on audit_log
GRANT SELECT ON TABLE source_documents, doc_sections TO bot_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE chat_messages, pending_questions, throttle_state TO bot_role;
GRANT SELECT, INSERT ON TABLE audit_log TO bot_role;
GRANT USAGE, SELECT ON SEQUENCE
    chat_messages_id_seq,
    pending_questions_id_seq,
    audit_log_id_seq
TO bot_role;
```

**Enforcement Verification:** Integration tests MUST verify that `bot_role` fails with `InsufficientPrivilege` on `UPDATE`/`DELETE` against `source_documents`, `doc_sections`, and `audit_log`, and that `indexer_role` fails on `UPDATE source_documents SET raw_content = ...`.

---

## 4. Qdrant Contract (Hybrid Search & Atomic Versioned Upsert)

Target engine: **Qdrant `v1.20.3`**, SDK **`qdrant-client>=1.20.0`**.

### 4.1 Collection Naming (Embedding-Bound)

Collection names are deterministically derived from `RoleModelConfig.embedding` so changing embedding models never mixes incompatible vector spaces:

```text
kb_{embedding_slug}_d{dimensions}
```

- `embedding_slug`: lowercase `model` name with any non-`[a-z0-9]` sequence replaced by `_`, stripped of leading/trailing `_`, truncated to 48 chars.
- Examples:
  - `text-embedding-3-small` (1536d) -> `kb_text_embedding_3_small_d1536`
  - `bge-m3` (1024d) -> `kb_bge_m3_d1024`
  - `nomic-embed-text` (768d) -> `kb_nomic_embed_text_d768`

### 4.2 Vector Configuration (Hybrid Dense + Sparse BM25)

```python
vectors_config = {
    "dense": VectorParams(
        size=embedding_cfg.dimensions,
        distance=Distance.COSINE,
    )
}
sparse_vectors_config = {
    "sparse": SparseVectorParams(
        modifier=Modifier.IDF,  # Qdrant server-side IDF weighting (BM25-style)
    )
}
```

- **Sparse vector generation (Pure-Python, zero ML deps):** Deterministic term-frequency sparse vector over lowercased Unicode word tokens (RU + EN + code identifiers split on `_`, `-`, `/`, `.`, and `camelCase`/`PascalCase` boundaries), hashed deterministically (e.g., `blake2b` / `sha256` mod `2^31 - 1`) with sublinear TF (`1 + ln(tf)`) combined with Qdrant server-side `Modifier.IDF`. No `fastembed` or heavyweight ML packages are required in `indexer` or `tg-bot`. Both services MUST call the exact same shared function in `src/shared/qdrant_schema.py`.
- **Payload indexes** (created immediately on collection creation):
  - `doc_id`: `PayloadSchemaType.KEYWORD`
  - `doc_version`: `PayloadSchemaType.INTEGER`
  - `section_id`: `PayloadSchemaType.KEYWORD`
  - `source_type`: `PayloadSchemaType.KEYWORD`
  - `doc_kind`: `PayloadSchemaType.KEYWORD`

### 4.3 Child Chunk Payload Schema

Every point stored in Qdrant represents one **Child Chunk** linked to its **Parent Section** in `doc_sections`:

| Field | Type | Indexed | Description |
| --- | --- | --- | --- |
| `doc_id` | `str` | Yes | Matches `source_documents.doc_id` |
| `doc_version` | `int` | Yes | Version being indexed (`source_documents.sync_version`) |
| `section_id` | `str` (UUID) | Yes | FK to `doc_sections.section_id` (Parent expansion) |
| `source_type` | `str` | Yes | `gdrive` \| `local_md` \| `web` |
| `doc_kind` | `str` | Yes | `markdown` \| `code` |
| `title` | `str` | No | Document title |
| `folder_path` | `str` | No | Folder hierarchy path |
| `heading_path` | `list[str]` | No | Section breadcrumb array |
| `breadcrumb` | `str` | No | Rendered path, e.g. `Auth / OAuth2 > Token Refresh` |
| `source_url` | `str \| None` | No | Document URL |
| `section_url` | `str \| None` | No | Deep link to heading/section if available |
| `chunk_index` | `int` | No | 0-based chunk index within the section |
| `chunk_text` | `str` | No | Child text prefixed with breadcrumb |
| `is_code_summary` | `bool` | No | `True` for the LLM-generated summary chunk of a code file |
| `language` | `str \| None` | No | Code language if `doc_kind == 'code'` |

- **Deterministic Point ID:** `str(uuid5(NAMESPACE_URL, f"{doc_id}:v{doc_version}:{section_id}:{chunk_index}"))`.

### 4.4 Atomic Versioned Update Protocol

An active document MUST NEVER disappear from search during re-indexing, and a mid-run crash MUST NEVER leave stale or partial versions visible.

**Upsert Sequence (`job_type == 'upsert'`):**
1. Fetch `source_documents` by `doc_id`. If `is_deleted` is `True`, execute Delete Sequence instead. Let `v = source_documents.sync_version`. If `source_documents.indexed_version >= v`, mark job `done` (no-op).
2. **Preprocess:** Strip inline base64 images (`data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+` -> `[image omitted]`), normalize line endings.
3. **Chunk (Parent-Child):**
   - `doc_kind == 'markdown'`: Split by Markdown headings (`#`–`####`) preserving `heading_path` breadcrumbs. Parent section target ~800–1500 tokens (split oversized sections on paragraph/code-fence boundaries without breaking fenced code blocks). Child chunks ~250–400 tokens with ~40-token overlap, each prefixed with `[{title} | {breadcrumb}]\n`.
   - `doc_kind == 'code'` (3–5 KB files): Whole file (or top-level logical split if > max parent tokens) forms the Parent section. Generate a concise semantic summary (purpose, public symbols, key behavior, config/env vars) via `TRIAGE_MODEL`; store in `doc_sections.code_summary` and index it as child chunk `chunk_index = 0` (`is_code_summary = True`), followed by code child chunks (`chunk_index >= 1`).
4. **Write Parents:** Inside a Postgres transaction, delete any leftover failed-attempt rows `WHERE doc_id = $1 AND doc_version = $2` and insert all new `doc_sections` rows for `(doc_id, v)`.
5. **Write Vectors (New Version First):** Compute dense + sparse vectors in batches and upsert all points for `(doc_id, v)` to Qdrant with `wait=True`.
6. **Commit Point:** Update Postgres:
   ```sql
   UPDATE source_documents
   SET indexed_version = $2, updated_at = NOW()
   WHERE doc_id = $1 AND indexed_version < $2;
   ```
7. **Cleanup Old Versions (AFTER Commit Point):**
   - Qdrant `delete` with filter: `doc_id == $1 AND doc_version < $2` (`wait=True`).
   - Postgres `DELETE FROM doc_sections WHERE doc_id = $1 AND doc_version < $2`.
8. Mark `index_jobs.status = 'done'`, `locked_at = NULL`, `updated_at = NOW()`.

**Delete Sequence (`job_type == 'delete'` or `source_documents.is_deleted == TRUE`):**
*(Precondition: `syncer` sets `source_documents.is_deleted = TRUE` and increments `sync_version` before enqueueing `delete`. Source of truth is `source_documents.is_deleted`: if a `delete` job is claimed after the document was already revived (`is_deleted == FALSE`), `indexer` MUST NOT delete the revived document — it proceeds to Upsert if `indexed_version < sync_version`, else completes the stale job.)*
1. Qdrant `delete` all points where `doc_id == $1` (`wait=True`).
2. Postgres `DELETE FROM doc_sections WHERE doc_id = $1`.
3. Update `source_documents SET indexed_version = GREATEST(indexed_version, $2), updated_at = NOW() WHERE doc_id = $1 AND is_deleted = TRUE` (uses only `indexer_role` column-level grants and guards against concurrent revival).
4. Mark `index_jobs.status = 'done'`.

**Read-Side Consistency & Retrieval Score Scale (`tg-bot`):**
1. Hybrid search executes via `qdrant_client.query_batch_points` in **1 HTTP round-trip**:
   - **Query 0 (Hybrid RRF Ranking):** `Prefetch(using="dense", limit=dense_top_k)` + `Prefetch(using="sparse", limit=sparse_top_k)` fused via `FusionQuery(fusion=Fusion.RRF)`, returning ranked `SearchHit`s (`hit.score` = RRF rank score).
   - **Query 1 (Absolute Semantic Gate):** Top-1 `query_points(query=dense_vector, using="dense", limit=1, with_payload=False)` returning `top_dense_score` on the absolute Cosine similarity scale `[-1.0, 1.0]` (typically `[0.0, 1.0]`). *(If `sparse` is empty, only the single dense query runs and `top_dense_score = hits[0].score`.)*
   - Returns `HybridSearchResult(hits, top_dense_score, top_rrf_score)`.
2. **Passive Retrieval-First Score Contract (`retrieval.min_retrieval_score`):**
   - Because RRF is purely rank-based (irrelevant chat chatter still gets rank #1 and a non-zero RRF score), `min_retrieval_score` MUST NEVER be compared against raw RRF score.
   - When `retrieval.reranker_enabled == False`: gate on **`top_dense_score >= retrieval.min_retrieval_score`** (Cosine similarity `[-1.0, 1.0]`, default threshold `0.35`).
   - When `retrieval.reranker_enabled == True`: gate on **`top_reranker_score >= retrieval.min_retrieval_score`** (cross-encoder relevance `[0.0, 1.0]`).
   - Persist this gating value into `pending_questions.top_retrieval_score`, and log full breakdown `{"dense": top_dense_score, "rrf": top_rrf_score, "reranker": top_reranker_score}` into `audit_log.scores`.
3. Collect unique `section_id`s from `hits` preserving RRF rank order; fetch parent sections from Postgres with:
   ```sql
   SELECT s.*, d.title, d.source_url, d.folder_path, d.doc_kind, d.language
   FROM doc_sections s
   JOIN source_documents d ON d.doc_id = s.doc_id
   WHERE s.section_id = ANY($1::uuid[])
     AND s.doc_version = d.indexed_version
     AND d.is_deleted = FALSE;
   ```
   This guarantees zero stale/duplicate versions even if a search lands between Steps 5 and 7 of re-indexing.

---

## 5. Shared Python / Pydantic Contracts (`src/shared/contracts.py`)

Architect-Reviewer owns `src/shared/contracts.py`. All services import these canonical definitions.

```python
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


class NormalizedDocument(BaseModel):
    """Canonical output emitted by any KnowledgeSource plugin."""
    model_config = ConfigDict(frozen=True)

    source_type: SourceType
    external_id: str
    title: str
    raw_content: str
    content_hash: str                        # sha256 hex of normalized raw_content
    doc_kind: DocKind
    mime_type: str = "text/markdown"
    language: str | None = None
    folder_path: str = ""
    source_url: str | None = None
    source_modified_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        return f"{self.source_type.value}:{self.external_id}"


@runtime_checkable
class KnowledgeSource(Protocol):
    """Pluggable ingestion source contract implemented inside syncer."""

    @property
    def source_type(self) -> SourceType: ...

    def list_documents(self) -> AsyncIterator[NormalizedDocument]:
        """Yield all currently active documents from the source.
        Syncer detects deletions by reconciling yielded doc_ids against Postgres
        for this source_type."""
        ...

    async def healthcheck(self) -> bool: ...


class SectionRecord(BaseModel):
    """Parent section stored in PostgreSQL doc_sections."""
    model_config = ConfigDict(frozen=True)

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
    top_dense_score: float = 0.0             # Absolute Cosine similarity [-1..1] for gating
    top_rrf_score: float = 0.0               # Highest fused RRF rank score


class RetrievedContext(BaseModel):
    """Parent-expanded context unit passed to Answer/Triage prompts."""
    model_config = ConfigDict(frozen=True)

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
    actively_discussed: bool = False         # True if colleagues are actively troubleshooting right now
    human_resolver_message_id: int | None = None
    reason: str = ""


class PendingQuestion(BaseModel):
    """Mirror of PostgreSQL pending_questions row."""
    model_config = ConfigDict(frozen=True)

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
    api_key_env: str | None = None           # Env var name; None or 'ollama' for local Ollama
    model: str
    dimensions: int | None = None            # Required for embedding role (collection & length check)
    send_dimensions_param: bool = False      # Opt-in: pass `dimensions=` to embeddings.create() (OpenAI Matryoshka)
    num_ctx: int | None = None               # Explicit context window sent via extra_body for Ollama
    temperature: float = 0.0
    timeout_s: float = 60.0
    max_retries: int = 3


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
    SERVICE_ACCOUNT = "service_account"
    OAUTH2 = "oauth2"


class LocalMarkdownSourceConfig(BaseModel):
    """Configuration for LocalMarkdownSource."""
    model_config = ConfigDict(frozen=True)

    type: Literal["local_md"] = "local_md"
    root_dir: str
    base_url: str | None = None
    ignore_patterns: list[str] | None = None
    max_markdown_bytes: int = Field(default=10_485_760, ge=1024)


class GDriveSourceConfig(BaseModel):
    """Configuration for GoogleDriveSource supporting BOTH Service Account & OAuth2."""
    model_config = ConfigDict(frozen=True)

    type: Literal["gdrive"] = "gdrive"
    auth_mode: GDriveAuthMode = GDriveAuthMode.SERVICE_ACCOUNT
    credentials_env: str = "GOOGLE_SERVICE_ACCOUNT_JSON"  # File path OR inline JSON
    root_folder_ids: list[str] = Field(min_length=1)
    include_shared_drives: bool = True
    export_gdocs_as: Literal["text/markdown", "text/html"] = "text/markdown"


SourceConfig = Annotated[
    LocalMarkdownSourceConfig | GDriveSourceConfig,
    Field(discriminator="type"),
]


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

    def qdrant_collection_name(self) -> str:
        assert self.embedding.dimensions is not None
        slug = re.sub(r"[^a-z0-9]+", "_", self.embedding.model.lower()).strip("_")[:48]
        return f"kb_{slug}_d{self.embedding.dimensions}"
```

### 5.1 Telegram Bot Behavioral Contracts (`tg-bot`)

1. **Topic Isolation:** Every query to `chat_messages`, `pending_questions`, and `throttle_state` scopes by `(chat_id, thread_id)` where `thread_id = message.message_thread_id or 0`.
2. **Fast Path (`@mention` or reply to bot message):**
   - Bypasses debouncer, triage, 5-minute delay, and (configurable) passive throttle.
   - Performs hybrid retrieval -> parent expansion -> `ANSWER_MODEL` synthesis -> replies directly to triggering message using Telegram HTML format.
   - Respects `shadow_mode`: in Shadow Mode, Fast Path still answers direct `@mention`/reply if `shadow_mode_affects_fast_path: false` (default), whereas Passive Path ALWAYS logs to `audit_log` (`shadow_logged`) without posting to the chat.
3. **Passive 5-Minute Delayed Watcher Pipeline:**
   - **Step 1 — Debouncer (`debounce_seconds`, default `15s`):** Consecutive messages from the same `(chat_id, thread_id, user_id)` within the debounce window are merged into the active `debouncing` row (`merged_message_ids` appended, `question_text` concatenated, `debounce_until` pushed forward).
   - **Step 2 — Retrieval-First Filter (no chat call below the gate; embeddings may still consume quota):** Once `debounce_until <= NOW()`, run `hybrid_search` on the merged text. Compute gating score: `top_reranker_score` if `retrieval.reranker_enabled` else `result.top_dense_score` (absolute Cosine similarity — NEVER RRF rank score). If `gating_score < retrieval.min_retrieval_score` or no active `doc_sections` survive read-side join, mark `status = 'skipped'` and log `triage_skip` — **no Triage LLM call is made**.
   - **Step 3 — Triage LLM (`TRIAGE_MODEL`):** Run structured `TriageResult` classification using recent `(chat_id, thread_id)` window. Proceed to `status = 'waiting_human'` (`due_at = created_at + passive_delay_seconds`) ONLY if `is_question and needs_kb and not is_addressed_to_human_only and confidence >= triage_min_confidence`.
   - **Step 4 — 5-Minute Judge (`due_at <= NOW()`):** Claim row (`status = 'judging'`), load all messages in `(chat_id, thread_id)` posted after `trigger_message_id`, run `JudgeResult`. If `already_answered or not answer_still_needed`, mark `resolved_by_human` and log `judge_skip`. If `actively_discussed` (or recent human messages within active discussion window) and `snooze_count < max_snoozes` and `now + snooze_seconds < expires_at`, atomically increment `snooze_count` in DB and push `due_at` forward by `snooze_seconds`.
   - **Step 5 — Dual Throttling:** Check BOTH `chat:{chat_id}:thread:{thread_id}` (cooldown + hourly cap) AND `user:{user_id}:chat:{chat_id}` (cooldown). If throttled, mark `skipped` and log `throttled`.
   - **Step 6 — Fresh Context Check, Answer & Send / Shadow Log:** Re-fetch active `doc_sections` for `retrieved_section_ids`. If **any** saved section is no longer active (`len(active_sections) < len(unique_saved_ids)`, e.g., document was re-indexed or deleted during the 5-minute window), re-run `rag.retrieve(question_text)` once and re-check `min_retrieval_score`. Generate HTML answer via `ANSWER_MODEL`. If `shadow_mode: true`, write to `audit_log(event_type='shadow_answer')`, set `pending_questions.status = 'shadow_logged'`, and optionally mirror diagnostic preview to `shadow_chat_id` (`TELEGRAM_SHADOW_CHAT_ID`). Otherwise send reply to `trigger_message_id`.
4. **Deleted-Message Handling:** If Telegram returns `TelegramBadRequest` indicating message to reply to was not found (`message to be replied not found` / `replied message not found`), do NOT post an unthreaded orphan message; mark `pending_questions.status = 'deleted'`, `chat_messages.is_deleted = TRUE`, and log `deleted_before_reply`.
5. **HTML Formatter Contract:**
   - Strictly Telegram `ParseMode.HTML` (`<b>`, `<i>`, `<code>`, `<pre>`, `<a href="...">`). All untrusted document/user text MUST be escaped via `html.escape(..., quote=True)`.
   - Every answer MUST include a compact "Источники / Sources" block with clickable `<a href="{section_url or source_url}">{title}</a>` and section breadcrumb (`Section A › Section B`) when URL is present (or plain title + breadcrumb for local files without URL).
   - Truncate/split cleanly below `max_answer_chars` (default `3500`, safely under Telegram's 4096-char limit) without breaking HTML tags.

---

## 6. `config.yaml` Contract

The maintained example is [config.example.yaml](../config.example.yaml). Copy it to the
Git-ignored local `config.yaml`; do not copy obsolete model defaults from historical documents.
Secrets are supplied through the environment. `load_config` does not load `.env` by itself;
Compose passes the configured values to each service.

## 7. Current Implementation Addenda

- Direct requests now share the absolute relevance gate with the passive path. Rejections
  do not call ANSWER_MODEL and do not attach unrelated citations.
- A forum topic-root reply is not a direct request. Explicit mentions and genuine replies
  to a substantive bot message remain direct requests.
- `retrieval.decompose_questions` (default true) and `max_subqueries` (default 4, range 2–6)
  enable bounded compound-query planning only after the initial relevance gate. Plans contain
  search queries, not answer facts. Simple queries incur no extra planning chat call.
- Planned queries are embedded in one batch. Parents are merged with deduplication and a
  shared context budget; planner errors fall back to the original retrieval. The planner is
  bot-local (`src/tg_bot/query_planner.py`); retrieval metadata lives in `src/tg_bot/rag.py`.
- System prompts are Markdown package resources. Editing them requires a rebuild and restart;
  see [prompts.md](prompts.md).
- The initial 15-second debounce buffer is in memory. Accepted waits, snooze and TTL are stored
  in PostgreSQL; complete crash recovery of every state has not been verified.
- A new embedding collection does not automatically reindex existing documents. An unchanged
  document does not get a new job from `make sync`; an explicit reindex workflow is still needed.

The v1.0 DDL remains the historical baseline. Migration 003 adds KB-scoped columns,
RLS policies, source identity and composite foreign keys; see [knowledge-bases.md](knowledge-bases.md).
Per-KB collections, chat/topic bindings and scoped bot state supersede the earlier single-root assumption. See [current-state.md](current-state.md) for the
implemented guarantees and gaps; a baseline requirement is not evidence of its fulfillment.

## MediaWiki source addendum

`MediaWikiSourceConfig` (`type=web`, `adapter=mediawiki`) emits `SourceType.WEB`
documents, scoped by KB/source and identified by MediaWiki page ID. The source
checks robots and an explicitly configured license, collects a complete bounded
namespace-0 inventory, and requests pinned revision IDs in batches. No external
link crawling, browser rendering or media fetching is performed.

Migration 004 adds optional `doc_sections.attribution`. `SourceAttribution` is staged
with the same section version and propagates through parent expansion, contexts and
citations. Source metadata alone is not used to attribute older indexed text.
Details and known extraction limits: [MediaWiki](mediawiki.md).
