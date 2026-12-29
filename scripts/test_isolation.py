"""Run real PG/Qdrant integration tests on temporary, isolated Docker services.

No Compose, real .env, host bind mounts, production volumes, Telegram or model API.
Only containers/network created by this invocation are removed.
"""

from __future__ import annotations

import subprocess
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def docker(*args: str, **kwargs):
    if "stdout" in kwargs or "capture_output" in kwargs:
        return subprocess.run(["docker", *args], check=True, **kwargs)
    result = subprocess.run(["docker", *args], capture_output=True, **kwargs)
    print(result.stdout.decode(), end="", flush=True)
    print(result.stderr.decode(), end="", flush=True)
    result.check_returncode()
    return result


def main() -> None:
    suffix = uuid.uuid4().hex[:12]
    network, pg, qd, runner = (f"kb-test-{part}-{suffix}" for part in ("net", "pg", "qd", "runner"))
    image = "knowledge-bot-isolation-tests:local"
    docker("build", "--target", "tests", "-t", image, str(ROOT))
    docker("network", "create", "--internal", network, stdout=subprocess.DEVNULL)
    try:
        docker(
            "run",
            "-d",
            "--rm",
            "--name",
            pg,
            "--network",
            network,
            "--network-alias",
            "test-postgres",
            "-e",
            "POSTGRES_PASSWORD=test-only",
            "-e",
            "POSTGRES_DB=kb_test",
            "postgres:19-alpine",
            stdout=subprocess.DEVNULL,
        )
        docker(
            "run",
            "-d",
            "--rm",
            "--name",
            qd,
            "--network",
            network,
            "--network-alias",
            "test-qdrant",
            "qdrant/qdrant:v1.20.3",
            stdout=subprocess.DEVNULL,
        )
        for _ in range(90):
            result = subprocess.run(
                [
                    "docker",
                    "exec",
                    pg,
                    "psql",
                    "-h",
                    "127.0.0.1",
                    "-U",
                    "postgres",
                    "-d",
                    "kb_test",
                    "-Atqc",
                    "SELECT 1",
                ],
                capture_output=True,
            )
            if result.returncode == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError("Temporary test PostgreSQL did not become ready")

        def sql(text: str) -> None:
            docker(
                "exec",
                "-i",
                pg,
                "psql",
                "-v",
                "ON_ERROR_STOP=1",
                "-U",
                "postgres",
                "-d",
                "kb_test",
                input=text.encode(),
                stdout=subprocess.DEVNULL,
            )

        sql((ROOT / "migrations/001_initial_schema.sql").read_text())
        # Same least-privilege grants as deployment, with fixed test-only passwords.
        script = (ROOT / "migrations/002_roles_and_grants.sh").read_bytes()
        docker(
            "exec",
            "-i",
            "-e",
            "POSTGRES_DB=kb_test",
            "-e",
            "POSTGRES_USER=postgres",
            "-e",
            "POSTGRES_SYNCER_PASSWORD=test-only",
            "-e",
            "POSTGRES_INDEXER_PASSWORD=test-only",
            "-e",
            "POSTGRES_BOT_PASSWORD=test-only",
            pg,
            "sh",
            input=script,
            stdout=subprocess.DEVNULL,
        )
        # Seed a legacy row before migration to test preservation.
        sql(
            "INSERT INTO source_documents(doc_id,source_type,external_id,title,mime_type,"
            "doc_kind,content_hash,raw_content) VALUES ('local_md:legacy.md','local_md',"
            "'legacy.md','Legacy','text/markdown','markdown','old-hash','Legacy content');"
        )
        sql((ROOT / "migrations/003_knowledge_bases.sql").read_text())
        sql((ROOT / "migrations/003_knowledge_bases.sql").read_text())
        sql((ROOT / "migrations/004_section_attribution.sql").read_text())
        sql((ROOT / "migrations/004_section_attribution.sql").read_text())
        sql("INSERT INTO knowledge_bases(kb_id,title) VALUES ('serbia','Serbia');")
        docker(
            "run",
            "-d",
            "--name",
            runner,
            "--network",
            network,
            "-e",
            "TEST_POSTGRES_HOST=test-postgres",
            "-e",
            "TEST_QDRANT_URL=http://test-qdrant:6333",
            image,
            "-q",
            "tests/test_kb_integration.py",
            "-p",
            "no:cacheprovider",
            stdout=subprocess.DEVNULL,
        )
        status = docker("wait", runner, capture_output=True, text=True).stdout.strip()
        docker("logs", runner)
        if status != "0":
            raise RuntimeError(f"Isolated integration tests failed: exit {status}")
    finally:
        for container in (runner, pg, qd):
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
        subprocess.run(["docker", "network", "rm", network], capture_output=True)


if __name__ == "__main__":
    main()
