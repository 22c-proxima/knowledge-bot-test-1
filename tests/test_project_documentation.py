"""Keep public documentation, package metadata and local-data exclusions coherent."""

import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class ProjectDocumentationTests(unittest.TestCase):
    def test_license_and_readme_metadata(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        self.assertEqual(project["license"], "MIT")
        self.assertEqual(project["readme"], "README.md")
        self.assertIn("LICENSE", project["license-files"])
        self.assertTrue((ROOT / project["readme"]).is_file())
        self.assertIn("Permission is hereby granted", (ROOT / "LICENSE").read_text())
        self.assertIn("CC BY-SA", (ROOT / "docs/licensing.md").read_text())

    def test_docker_receives_required_package_metadata(self):
        dockerfile = (ROOT / "Dockerfile").read_text()
        self.assertEqual(dockerfile.count("COPY pyproject.toml uv.lock README.md LICENSE ./"), 4)
        ignored = (ROOT / ".dockerignore").read_text().splitlines()
        self.assertIn("!README.md", ignored)
        self.assertIn("!LICENSE", ignored)
        self.assertNotIn("!.env", ignored)
        self.assertNotIn("!data/", ignored)

    def test_documentation_local_links_exist(self):
        files = [ROOT / "README.md", ROOT / "data/README.md", ROOT / ".devcontainer/README.md"]
        files += list((ROOT / "docs").rglob("*.md"))
        files += list((ROOT / "src").glob("*/README.md"))
        for filename in files:
            text = re.sub(r"(?ms)^```.*?^```[^\n]*", "", filename.read_text())
            for target in re.findall(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", text):
                url = urlsplit(target.strip().strip("<>"))
                if url.scheme or not url.path:
                    continue
                with self.subTest(file=str(filename.relative_to(ROOT)), target=target):
                    self.assertTrue((filename.parent / unquote(url.path)).exists())

    @unittest.skipUnless(shutil.which("git"), "git is required")
    def test_examples_and_readmes_trackable_but_runtime_data_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for directory in ("", "data", "src", "scripts", "tests", ".devcontainer"):
                source = ROOT / directory / ".gitignore"
                target = root / directory / ".gitignore"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            cases = {
                ".env": True,
                ".env.local": True,
                ".env.example": False,
                "config.yaml": True,
                "config.example.yaml": False,
                "data/README.md": False,
                "data/.gitignore": False,
                "data/knowledge/article.md": True,
                "data/evaluation/report.json": True,
                ".devcontainer/.freehand/auth.json": True,
                "src/tg_bot/__pycache__/test.pyc": True,
                "src/tg_bot/prompt_templates/answer_common.md": False,
            }
            for name, ignored in cases.items():
                result = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", name])
                with self.subTest(name=name):
                    self.assertEqual(result.returncode, 0 if ignored else 1)


if __name__ == "__main__":
    unittest.main()
