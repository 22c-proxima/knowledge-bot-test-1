"""Run Docker Compose on the host or inside a devcontainer using the host daemon.

Usage: python scripts/compose.py up -d postgres qdrant
Bind sources are translated using the current container's mount table when needed.
The generated override contains paths only, never resolved environment secrets.
"""

from __future__ import annotations

import json
import ntpath
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    base = ["docker", "compose", "--project-directory", str(ROOT), "-f", str(ROOT / "compose.yaml")]
    mounts = []
    if os.environ.get("REMOTE_CONTAINERS") or Path("/.dockerenv").exists():
        result = subprocess.run(
            ["docker", "inspect", os.environ.get("HOSTNAME", "")],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            mounts = json.loads(result.stdout)[0].get("Mounts", [])
    mounts = sorted(
        [m for m in mounts if m["Type"] == "bind"],
        key=lambda m: len(m["Destination"]), reverse=True,
    )
    if not mounts:
        return subprocess.call(base + sys.argv[1:], cwd=ROOT)

    # This output includes secrets: keep it in memory, never write or print it.
    result = subprocess.run(base + ["config", "--format", "json"], capture_output=True, text=True, cwd=ROOT)
    if result.returncode:
        print("Compose configuration failed; run docker compose config --quiet for diagnostics.", file=sys.stderr)
        return result.returncode
    config = json.loads(result.stdout)
    services = {}
    for name, service in config["services"].items():
        overrides = []
        for volume in service.get("volumes", []):
            if volume["type"] != "bind":
                continue
            source = Path(volume["source"])
            for mount in mounts:
                destination = Path(mount["Destination"])
                if source.is_relative_to(destination):
                    parts = source.relative_to(destination).parts
                    host = mount["Source"]
                    translated = ntpath.join(host, *parts) if ntpath.splitdrive(host)[0] else str(Path(host).joinpath(*parts))
                    overrides.append({
                        "type": "bind", "source": translated, "target": volume["target"],
                        "read_only": volume.get("read_only", False),
                        "bind": {"create_host_path": False},
                    })
                    break
            else:
                raise RuntimeError(f"No host bind mapping for {volume['target']} in {name}")
        if overrides:
            services[name] = {"volumes": overrides}
    if not services:
        return subprocess.call(base + sys.argv[1:], cwd=ROOT)
    with tempfile.TemporaryDirectory(prefix="knowledge-bot-compose-") as directory:
        override = Path(directory) / "host-paths.json"
        override.write_text(json.dumps({"services": services}), encoding="utf-8")
        override.chmod(0o600)
        return subprocess.call(base + ["-f", str(override)] + sys.argv[1:], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
