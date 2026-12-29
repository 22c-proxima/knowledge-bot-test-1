"""Migration safety tests: no SQL interpolation, model calls, or auto-restart."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kb_migrate_script", ROOT / "scripts/migrate.py")
migration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migration)


class MigrationScriptTests(unittest.TestCase):
    def test_catalog_and_markers_encode_values_instead_of_interpolating_sql(self):
        hostile = "Title '); DROP TABLE knowledge_bases; --"
        sql = migration.catalog_sql([{"id": "default", "title": hostile}])
        self.assertNotIn(hostile, sql)
        self.assertIn("jsonb_to_recordset", sql)
        for write in (False, True):
            sql = migration.marker_sql("destination-hostile'", "source-hostile'", write=write)
            self.assertNotIn("destination-hostile'", sql)
            self.assertNotIn("source-hostile'", sql)

    def test_vector_job_failure_always_cleans_up_without_auto_restart(self):
        compose = MagicMock()
        run = MagicMock(return_value=MagicMock(stdout="1"))
        with (
            patch.object(migration, "compose", compose),
            patch.object(migration.subprocess, "run", run),
            self.assertRaises(RuntimeError),
        ):
            migration.vector_job()
        self.assertEqual(run.call_args.args[0][:3], ["docker", "rm", "-f"])
        self.assertFalse(any("start" in call.args for call in compose.call_args_list))
        args = compose.call_args.args
        self.assertIn("--no-deps", args)
        self.assertIn("indexer", args)
        self.assertNotIn("tg-bot", args)

    def test_vector_job_reads_completed_container_logs(self):
        compose = MagicMock()
        run = MagicMock(
            side_effect=[MagicMock(stdout="0"), MagicMock(stdout='{"points": 2}'), MagicMock()]
        )
        with (
            patch.object(migration, "compose", compose),
            patch.object(migration.subprocess, "run", run),
        ):
            self.assertEqual(migration.vector_job(), {"points": 2})
        self.assertEqual(run.call_args_list[0].args[0][:2], ["docker", "wait"])
        self.assertEqual(run.call_args_list[1].args[0][:2], ["docker", "logs"])


class ExistingScopedIndexTests(unittest.IsolatedAsyncioTestCase):
    async def test_adopts_only_explicitly_scoped_matching_index_without_writing_vectors(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from uuid import uuid4

        from qdrant_client import models

        from indexer.migrate_legacy import migrate_legacy_vectors
        from shared.contracts import ChunkPayload, ModelEndpointConfig, RoleModelConfig

        endpoint = ModelEndpointConfig(model="test", base_url="http://unused", dimensions=2)
        role = RoleModelConfig(embedding=endpoint, triage=endpoint, answer=endpoint)
        payload = ChunkPayload(
            kb_id="default",
            source_id="default",
            doc_id="local_md:test.md",
            doc_version=1,
            section_id=uuid4(),
            source_type="local_md",
            doc_kind="markdown",
            title="Test",
            breadcrumb="Test",
            chunk_index=0,
            chunk_text="Test",
        ).model_dump(mode="json")
        client = MagicMock()
        client.collection_exists = AsyncMock(return_value=False)
        client.count = AsyncMock(return_value=SimpleNamespace(count=1))
        params = SimpleNamespace(
            vectors={"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)},
            sparse_vectors={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        client.get_collection = AsyncMock(
            return_value=SimpleNamespace(config=SimpleNamespace(params=params))
        )
        client.scroll = AsyncMock(return_value=([SimpleNamespace(payload=payload)], None))
        client.upsert = AsyncMock()
        with patch("indexer.migrate_legacy.ensure_collection", new_callable=AsyncMock):
            result = await migrate_legacy_vectors(client, role)
            self.assertTrue(result["existing_scoped_index"])
            client.upsert.assert_not_awaited()
            for replacement in (
                {**payload, "kb_id": "serbia"},
                {k: v for k, v in payload.items() if k != "kb_id"},
            ):
                client.scroll.return_value = ([SimpleNamespace(payload=replacement)], None)
                with self.assertRaises(RuntimeError):
                    await migrate_legacy_vectors(client, role)
            params.vectors["dense"] = models.VectorParams(size=3, distance=models.Distance.COSINE)
            with self.assertRaises(RuntimeError):
                await migrate_legacy_vectors(client, role)
