"""Check the lifecycle entry point without installing packages or Freehand."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class PostCreateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config_dir = self.root / ".devcontainer"
        self.config_dir.mkdir()
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        shutil.copyfile(ROOT / ".devcontainer/post_create.sh", self.config_dir / "post_create.sh")
        self.setup = self.config_dir / "setup-freehand.sh"
        self.setup.write_text('echo freehand >> "$CHECK_LOG"\n')
        self.make = self.bin_dir / "make"
        self.make.write_text(
            '#!/bin/sh\ntest "$1" = install || exit 1\necho "make:$PWD" >> "$CHECK_LOG"\n'
        )
        self.make.chmod(0o755)
        self.log = self.root / "order.log"
        self.env = dict(
            os.environ, PATH=f"{self.bin_dir}:{os.environ['PATH']}", CHECK_LOG=str(self.log)
        )

    def run_setup(self):
        return subprocess.run(
            ["bash", str(self.config_dir / "post_create.sh")],
            env=self.env,
            cwd=self.root.parent,
            capture_output=True,
            text=True,
        )

    def test_hook_order_and_working_directory(self):
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.log.read_text().splitlines(), ["freehand", f"make:{self.root}"])
        config = json.loads((ROOT / ".devcontainer/devcontainer.json").read_text())
        self.assertEqual(config["postCreateCommand"], "bash .devcontainer/post_create.sh")

    def test_freehand_failure_stops_before_make(self):
        self.setup.write_text("exit 7\n")
        result = self.run_setup()
        self.assertEqual(result.returncode, 7)
        self.assertFalse(self.log.exists())
        self.assertNotIn("setup complete", result.stdout)

    def test_make_failure_does_not_claim_success(self):
        self.make.write_text("#!/bin/sh\nexit 9\n")
        result = self.run_setup()
        self.assertEqual(result.returncode, 9)
        self.assertNotIn("setup complete", result.stdout)


if __name__ == "__main__":
    unittest.main()
