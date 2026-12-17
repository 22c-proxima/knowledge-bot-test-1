"""Bootstrap tests use temporary templates and mocks, never pip, uv or real secrets."""

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("project_install", ROOT / "scripts/install.py")
INSTALL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALL)


class InstallTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / ".env.example").write_text("ANSWER_API_KEY=sk-replace-me\n")
        (self.root / "config.example.yaml").write_text("telegram:\n  allowed_chat_ids: []\n")

    def prepare(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return INSTALL.prepare_configs(self.root)

    def test_missing_configs_are_copied_and_bind_dirs_created(self):
        self.assertEqual(self.prepare(), [".env", "config.yaml"])
        for template, name, _ in INSTALL.CONFIGS:
            self.assertEqual((self.root / template).read_bytes(), (self.root / name).read_bytes())
        self.assertTrue((self.root / "data/knowledge").is_dir())
        self.assertTrue((self.root / "secrets/gdrive").is_dir())
        if os.name == "posix":
            self.assertEqual((self.root / ".env").stat().st_mode & 0o777, 0o600)

    def test_existing_configs_bytes_and_mtime_preserved(self):
        (self.root / ".env").write_text("ANSWER_API_KEY=private-test-value\n")
        (self.root / "config.yaml").write_text("custom: true\n")
        before = {
            name: ((self.root / name).read_bytes(), (self.root / name).stat().st_mtime_ns)
            for _, name, _ in INSTALL.CONFIGS
        }
        self.assertEqual(self.prepare(), [])
        for name, (content, modified) in before.items():
            self.assertEqual((self.root / name).read_bytes(), content)
            self.assertEqual((self.root / name).stat().st_mtime_ns, modified)

    def test_only_missing_file_is_copied(self):
        (self.root / ".env").write_text("local settings\n")
        self.assertEqual(self.prepare(), ["config.yaml"])
        self.assertEqual((self.root / ".env").read_text(), "local settings\n")

    def test_directory_instead_of_config_is_rejected(self):
        (self.root / ".env").mkdir()
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            INSTALL.prepare_configs(self.root)

    def test_placeholder_report_never_prints_values(self):
        self.prepare()
        (self.root / ".env").write_text(
            "ANSWER_API_KEY=private-value-never-log\nTRIAGE_API_KEY=sk-replace-me\n"
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            INSTALL.explain_configuration(self.root)
        text = output.getvalue()
        self.assertIn("TRIAGE_API_KEY", text)
        self.assertIn("telegram.allowed_chat_ids", text)
        self.assertNotIn("private-value-never-log", text)
        self.assertNotIn("sk-replace-me", text)

    def test_sync_uses_lock_and_includes_bot_dependencies(self):
        with (
            patch.object(INSTALL, "ensure_uv", return_value="fake-uv"),
            patch.object(INSTALL.subprocess, "run") as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            INSTALL.install_dependencies(self.root)
        run.assert_called_once_with(
            ["fake-uv", "sync", "--locked", "--all-extras"], cwd=self.root, check=True
        )

    def test_installed_uv_is_reused_without_bootstrap(self):
        with (
            patch.object(INSTALL.shutil, "which", return_value="/usr/bin/uv"),
            patch.object(INSTALL.subprocess, "run") as run,
        ):
            self.assertEqual(INSTALL.ensure_uv(), "/usr/bin/uv")
        run.assert_not_called()

    def test_missing_uv_bootstraps_in_user_cache_not_system(self):
        cache = self.root / "cache"
        environment = cache / "knowledge-bot/bootstrap-uv"
        uv = INSTALL.venv_executable(environment, "uv")

        def process(*args, **kwargs):
            if "install" in args[0]:
                uv.parent.mkdir(parents=True, exist_ok=True)
                uv.touch()

        with (
            patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache)}),
            patch.object(INSTALL.shutil, "which", return_value=None),
            patch.object(INSTALL.subprocess, "run", side_effect=process) as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(INSTALL.ensure_uv(), str(uv))
        self.assertEqual(run.call_count, 2)
        self.assertEqual(
            run.call_args_list[0].args[0], [sys.executable, "-m", "venv", str(environment)]
        )
        self.assertNotIn("sudo", str(run.call_args_list))
        self.assertNotIn("--user", str(run.call_args_list))

    def test_config_only_does_not_install_dependencies(self):
        with (
            patch.object(INSTALL, "ROOT", self.root),
            patch.object(sys, "argv", ["install.py", "--config-only"]),
            patch.object(INSTALL, "install_dependencies") as install,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(INSTALL.main(), 0)
        install.assert_not_called()

    def test_dependency_failure_is_not_reported_as_success(self):
        with (
            patch.object(INSTALL, "ROOT", self.root),
            patch.object(sys, "argv", ["install.py"]),
            patch.object(
                INSTALL,
                "install_dependencies",
                side_effect=subprocess.CalledProcessError(9, ["uv"]),
            ),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(INSTALL.main(), 1)


if __name__ == "__main__":
    unittest.main()
