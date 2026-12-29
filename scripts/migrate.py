"""Back up PostgreSQL, stop apps and apply KB migrations; never restart automatically.

Use after `make build`. No password is passed in CLI arguments or printed. Failed
migrations leave services stopped. Existing volumes and legacy vectors are retained.
"""

from __future__ import annotations

import base64
import gzip
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = [sys.executable, str(ROOT / "scripts/compose.py")]
APPS = ["syncer", "indexer", "tg-bot"]


def compose(*args: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(COMPOSE + list(args), cwd=ROOT, check=True, **kwargs)


def psql(sql: str) -> str:
    result = compose(
        "exec",
        "-T",
        "postgres",
        "sh",
        "-c",
        'exec psql -X -q -t -A -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"',
        input=sql.encode(),
        capture_output=True,
    )
    return result.stdout.decode().strip()


def catalog_sql(catalog: list[dict[str, str]]) -> str:
    encoded = base64.b64encode(json.dumps(catalog, ensure_ascii=False).encode()).decode()
    return f"""BEGIN;
    UPDATE knowledge_bases SET enabled = false;
    INSERT INTO knowledge_bases(kb_id,title,enabled)
    SELECT id,title,true FROM jsonb_to_recordset(
      convert_from(decode('{encoded}','base64'),'UTF8')::jsonb) AS kb(id text,title text)
    ON CONFLICT(kb_id) DO UPDATE SET title=EXCLUDED.title,enabled=true;
    COMMIT;"""


def marker_sql(destination: str, source: str, *, write: bool = False) -> str:
    encoded = base64.b64encode(
        json.dumps({"destination": destination, "source": source}).encode()
    ).decode()
    obj = f"convert_from(decode('{encoded}','base64'),'UTF8')::jsonb"
    if write:
        return (
            "INSERT INTO kb_index_migrations(destination,source) "
            "SELECT j->>'destination',j->>'source' "
            f"FROM (SELECT {obj} AS j) q ON CONFLICT(destination) DO NOTHING;"
        )
    return f"SELECT source FROM kb_index_migrations WHERE destination=({obj})->>'destination';"


def vector_job(*args: str) -> dict:
    """Detached run + wait/logs avoids lost attach output with a remote Docker daemon."""
    name = "kb-migration-" + uuid4().hex[:12]
    try:
        compose(
            "run",
            "-d",
            "--no-deps",
            "--name",
            name,
            "--entrypoint",
            "python",
            "indexer",
            "-m",
            "indexer.migrate_legacy",
            *args,
            capture_output=True,
        )
        status = subprocess.run(
            ["docker", "wait", name], check=True, capture_output=True, text=True
        )
        if status.stdout.strip() != "0":
            raise RuntimeError("Vector migration process failed; keep applications stopped")
        logs = subprocess.run(["docker", "logs", name], check=True, capture_output=True, text=True)
        return json.loads(logs.stdout)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def main() -> int:
    try:
        import yaml
    except ImportError:
        venv = ROOT / ".venv/bin/python"
        if venv.exists() and Path(sys.executable) != venv:
            os.execv(str(venv), [str(venv), __file__, *sys.argv[1:]])
        raise RuntimeError("Run make install first") from None
    config = Path(os.environ.get("CONFIG_FILE", ROOT / "config.yaml"))
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    catalog = raw.get("knowledge_bases", [{"id": "default", "title": "Основная база знаний"}])
    # Validate before stopping anything; model/config errors never echo secret values.
    from shared.config import AppConfig

    try:
        validated = AppConfig.model_validate(raw)
    except Exception:
        raise RuntimeError(
            "Invalid config; validate knowledge bases, sources and bindings"
        ) from None
    compose("stop", *APPS)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    backup = ROOT / "data/backups" / stamp
    backup.mkdir(parents=True, mode=0o700)
    shutil.copyfile(config, backup / "config.yaml")
    (backup / "config.yaml").chmod(0o600)
    dump = backup / "postgres.dump"
    with dump.open("xb") as stream:
        dump.chmod(0o600)
        compose(
            "exec",
            "-T",
            "postgres",
            "sh",
            "-c",
            'exec pg_dump -Fc -U "$POSTGRES_USER" -d "$POSTGRES_DB"',
            stdout=stream,
        )
    with dump.open("rb") as stream:
        compose("exec", "-T", "postgres", "pg_restore", "--list", stdin=stream, capture_output=True)
    if not dump.stat().st_size:
        raise RuntimeError("Empty backup; refusing to migrate")
    print(f"Backup saved: {backup.relative_to(ROOT)}", flush=True)
    for migration in sorted((ROOT / "migrations").glob("[0-9][0-9][0-9]_*.sql")):
        if migration.name >= "003_":
            psql(migration.read_text())
    psql(catalog_sql(catalog))
    names = {
        "source": validated.llm.qdrant_collection_name(),
        "destination": validated.llm.qdrant_collection_name("default"),
    }
    marker = psql(marker_sql(**names))
    if marker:
        if marker != names["source"]:
            raise RuntimeError("Vector migration marker refers to a different source")
        print("Vector migration already recorded; legacy collection not copied again.", flush=True)
    else:
        exported = vector_job("--export")
        if exported["source"] != names["source"]:
            raise RuntimeError("Unexpected legacy backup source")
        if exported["archive"] is not None:
            archive = base64.b64decode(exported["archive"], validate=True)
            lines = gzip.decompress(archive).splitlines()
            if len(lines) != exported["points"] + 1:
                raise RuntimeError("Legacy vector backup is incomplete")
            vector_dump = backup / "qdrant-legacy.jsonl.gz"
            vector_dump.write_bytes(archive)
            vector_dump.chmod(0o600)
            del lines, archive
        del exported
        result = vector_job()
        if any(result.get(key) != names[key] for key in names):
            raise RuntimeError("Vector migration returned unexpected collection names")
        psql(marker_sql(**names, write=True))
        if result.get("existing_scoped_index"):
            print(
                f"Existing scoped vectors verified: {result['points']}; "
                "legacy source absent, nothing copied.",
                flush=True,
            )
        else:
            print(
                f"Legacy vectors copied and verified: {result['points']}; original retained.",
                flush=True,
            )
    print("Migrations complete. Applications remain stopped; start with make up / make bot.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError:
        print(
            "Migration command failed. Applications remain stopped; "
            "inspect safely before restarting.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
