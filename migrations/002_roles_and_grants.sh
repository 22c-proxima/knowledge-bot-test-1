#!/bin/sh
# Idempotently creates least-privilege PostgreSQL roles (syncer_role, indexer_role, bot_role)
# and applies exact grants per docs/contracts.md Section 3.3.
#
# Designed to run safely whether executed (+x) or sourced by postgres /docker-entrypoint-initdb.d/.

(
    set -eu

    SYNCER_PW="${POSTGRES_SYNCER_PASSWORD:-${SYNCER_DB_PASSWORD:-}}"
    INDEXER_PW="${POSTGRES_INDEXER_PASSWORD:-${INDEXER_DB_PASSWORD:-}}"
    BOT_PW="${POSTGRES_BOT_PASSWORD:-${BOT_DB_PASSWORD:-}}"

    if [ -z "$SYNCER_PW" ] || [ -z "$INDEXER_PW" ] || [ -z "$BOT_PW" ]; then
        echo "ERROR: POSTGRES_SYNCER_PASSWORD, POSTGRES_INDEXER_PASSWORD, and POSTGRES_BOT_PASSWORD must all be set." >&2
        exit 1
    fi

    psql -v ON_ERROR_STOP=1 \
         --username "$POSTGRES_USER" \
         --dbname "$POSTGRES_DB" \
         -v syncer_pw="$SYNCER_PW" \
         -v indexer_pw="$INDEXER_PW" \
         -v bot_pw="$BOT_PW" <<'EOSQL'
SELECT set_config('kb.syncer_pw', :'syncer_pw', false) AS ignored_syncer \gset
SELECT set_config('kb.indexer_pw', :'indexer_pw', false) AS ignored_indexer \gset
SELECT set_config('kb.bot_pw', :'bot_pw', false) AS ignored_bot \gset

DO $do$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'syncer_role') THEN
        EXECUTE format('CREATE ROLE syncer_role LOGIN PASSWORD %L', current_setting('kb.syncer_pw'));
    ELSE
        EXECUTE format('ALTER ROLE syncer_role WITH LOGIN PASSWORD %L', current_setting('kb.syncer_pw'));
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'indexer_role') THEN
        EXECUTE format('CREATE ROLE indexer_role LOGIN PASSWORD %L', current_setting('kb.indexer_pw'));
    ELSE
        EXECUTE format('ALTER ROLE indexer_role WITH LOGIN PASSWORD %L', current_setting('kb.indexer_pw'));
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'bot_role') THEN
        EXECUTE format('CREATE ROLE bot_role LOGIN PASSWORD %L', current_setting('kb.bot_pw'));
    ELSE
        EXECUTE format('ALTER ROLE bot_role WITH LOGIN PASSWORD %L', current_setting('kb.bot_pw'));
    END IF;
END
$do$;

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
EOSQL
)
