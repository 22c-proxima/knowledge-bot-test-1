-- Pin licensing and revision links to the SAME version as indexed parent text.
-- Existing sections remain unchanged and need no re-embedding.
BEGIN;
ALTER TABLE doc_sections ADD COLUMN IF NOT EXISTS attribution JSONB;
INSERT INTO schema_migrations(version) VALUES ('004_section_attribution') ON CONFLICT DO NOTHING;
COMMIT;
