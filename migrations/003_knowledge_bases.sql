-- Add isolated knowledge bases without changing legacy document/section IDs.
BEGIN;
CREATE TABLE IF NOT EXISTS schema_migrations(version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS knowledge_bases(
  kb_id TEXT PRIMARY KEY CHECK (kb_id ~ '^[a-z][a-z0-9_-]{0,47}$'),
  title TEXT NOT NULL, enabled BOOLEAN NOT NULL DEFAULT TRUE
);
INSERT INTO knowledge_bases(kb_id,title) VALUES ('default','Основная база знаний') ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS kb_index_migrations(
  destination TEXT PRIMARY KEY, source TEXT NOT NULL, migrated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
DO $migration$
DECLARE t TEXT;
BEGIN
 IF NOT EXISTS (SELECT 1 FROM schema_migrations WHERE version='003_knowledge_bases') THEN
  FOREACH t IN ARRAY ARRAY['source_documents','doc_sections','index_jobs','chat_messages','pending_questions','throttle_state','audit_log'] LOOP
   EXECUTE format('ALTER TABLE %I ADD COLUMN kb_id TEXT NOT NULL DEFAULT ''default'' REFERENCES knowledge_bases(kb_id)',t);
   EXECUTE format('ALTER TABLE %I ALTER COLUMN kb_id SET DEFAULT nullif(current_setting(''app.kb_id'',true),'''')',t);
   EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY',t);
   EXECUTE format('CREATE POLICY kb_isolation ON %I USING (kb_id = nullif(current_setting(''app.kb_id'',true),'''')) WITH CHECK (kb_id = nullif(current_setting(''app.kb_id'',true),''''))',t);
   EXECUTE format('CREATE INDEX ON %I(kb_id)',t);
  END LOOP;
  ALTER TABLE source_documents ADD COLUMN source_id TEXT NOT NULL DEFAULT 'default';
  ALTER TABLE source_documents DROP CONSTRAINT uq_source_documents_ext;
  ALTER TABLE source_documents ADD CONSTRAINT uq_source_identity UNIQUE(kb_id,source_type,source_id,external_id);
  ALTER TABLE source_documents ADD CONSTRAINT uq_doc_kb UNIQUE(doc_id,kb_id);
  ALTER TABLE doc_sections ADD CONSTRAINT fk_sections_kb FOREIGN KEY(doc_id,kb_id) REFERENCES source_documents(doc_id,kb_id) ON DELETE CASCADE;
  ALTER TABLE index_jobs ADD CONSTRAINT fk_jobs_kb FOREIGN KEY(doc_id,kb_id) REFERENCES source_documents(doc_id,kb_id) ON DELETE CASCADE;
  ALTER TABLE throttle_state DROP CONSTRAINT throttle_state_pkey;
  ALTER TABLE throttle_state ADD PRIMARY KEY(kb_id,scope_key);
  INSERT INTO schema_migrations(version) VALUES ('003_knowledge_bases');
 END IF;
END $migration$;
GRANT SELECT ON knowledge_bases TO syncer_role,indexer_role,bot_role;
COMMIT;
