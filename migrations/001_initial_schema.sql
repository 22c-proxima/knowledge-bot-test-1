-- Knowledge-Bot PostgreSQL 19 Initial Schema (Contract v1.0)
-- Must stay strictly synchronized with docs/contracts.md Section 3.1.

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
