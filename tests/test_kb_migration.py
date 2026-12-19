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
