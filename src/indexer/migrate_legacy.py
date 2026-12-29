"""Copy legacy vectors into the default KB, preserving point IDs and both vectors.

Run only under scripts/migrate.py with all application services stopped. No model
clients are constructed. The legacy collection is deliberately retained intact.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gzip
import io
import json

from qdrant_client import AsyncQdrantClient, models

from shared.config import load_config
from shared.contracts import ChunkPayload, RoleModelConfig
from shared.qdrant_schema import create_qdrant_client, ensure_collection


async def migrate_legacy_vectors(
    client: AsyncQdrantClient, role_config: RoleModelConfig, *, batch_size: int = 64
) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    source = role_config.qdrant_collection_name()
    destination = role_config.qdrant_collection_name("default")
    await ensure_collection(client, role_config, kb_id="default")
    if not await client.collection_exists(source):
        count = (await client.count(destination, exact=True)).count
        if count:
            info = await client.get_collection(destination)
            vectors = info.config.params.vectors
            dense = vectors.get("dense") if isinstance(vectors, dict) else None
            sparse = info.config.params.sparse_vectors or {}
            if (
                dense is None
                or dense.size != role_config.embedding.dimensions
                or dense.distance != models.Distance.COSINE
                or "sparse" not in sparse
                or sparse["sparse"].modifier != models.Modifier.IDF
            ):
                raise RuntimeError("Existing scoped destination has incompatible vector schema")
            offset, verified = None, 0
            while True:
                records, offset = await client.scroll(
                    destination, limit=128, offset=offset, with_payload=True, with_vectors=False
                )
                for record in records:
                    payload = record.payload or {}
                    if payload.get("kb_id") != "default" or not payload.get("source_id"):
                        raise RuntimeError(
                            "Existing destination is not an explicitly scoped default index"
                        )
                    ChunkPayload.model_validate(payload)
                    verified += 1
                if offset is None:
                    break
            if verified != count or (await client.count(destination, exact=True)).count != count:
                raise RuntimeError("Existing destination changed during verification")
            return {
                "source": source,
                "destination": destination,
                "points": count,
                "existing_scoped_index": True,
            }
        return {"source": source, "destination": destination, "points": 0}

    source_info = await client.get_collection(source)
    destination_info = await client.get_collection(destination)
    if (
        source_info.config.params.vectors != destination_info.config.params.vectors
        or source_info.config.params.sparse_vectors != destination_info.config.params.sparse_vectors
    ):
        raise RuntimeError("Legacy and destination vector schemas differ")

    original_count = (await client.count(source, exact=True)).count
    copied = 0
    offset = None
    while True:
        records, offset = await client.scroll(
            source, limit=batch_size, offset=offset, with_vectors=True, with_payload=True
        )
        points = []
        for record in records:
            payload = dict(record.payload or {})
            if payload.get("kb_id", "default") != "default":
                raise RuntimeError("Legacy collection contains a foreign knowledge base payload")
            if not record.vector:
                raise RuntimeError("Legacy point has no stored vectors")
            payload.update(kb_id="default", source_id=payload.get("source_id", "default"))
            points.append(models.PointStruct(id=record.id, vector=record.vector, payload=payload))
        if points:
            await client.upsert(destination, points=points, wait=True)
            # Verify content as well as count: no re-embedding, retokenizing or rekeying.
            stored = await client.retrieve(
                destination, ids=[p.id for p in points], with_vectors=True, with_payload=True
            )
            by_id = {str(p.id): p for p in stored}
            for expected in points:
                actual = by_id.get(str(expected.id))
                if (
                    actual is None
                    or actual.vector != expected.vector
                    or actual.payload != expected.payload
                ):
                    raise RuntimeError("Copied point failed vector/payload verification")
            copied += len(points)
        if offset is None:
            break
    final_count = (await client.count(destination, exact=True)).count
    if (
        copied != original_count
        or final_count != original_count
        or (await client.count(source, exact=True)).count != original_count
    ):
        raise RuntimeError("Migration counts differ; keep services stopped and inspect")
    return {"source": source, "destination": destination, "points": copied}


async def export_legacy_vectors(client: AsyncQdrantClient, role_config: RoleModelConfig) -> dict:
    """Return a portable gzip JSONL archive, not a new collection or model output."""
    source = role_config.qdrant_collection_name()
    if not await client.collection_exists(source):
        return {"source": source, "archive": None, "points": 0}
    info = await client.get_collection(source)
    data = io.BytesIO()
    count, offset = 0, None
    with gzip.GzipFile(fileobj=data, mode="wb") as stream:
        stream.write(
            (
                json.dumps({"collection": source, "config": info.config.model_dump(mode="json")})
                + "\n"
            ).encode()
        )
        while True:
            records, offset = await client.scroll(
                source, limit=64, offset=offset, with_vectors=True, with_payload=True
            )
            for record in records:
                stream.write((json.dumps(record.model_dump(mode="json")) + "\n").encode())
                count += 1
            if offset is None:
                break
    if count != (await client.count(source, exact=True)).count:
        raise RuntimeError("Legacy backup count changed; keep applications stopped")
    return {
        "source": source,
        "archive": base64.b64encode(data.getvalue()).decode(),
        "points": count,
    }


async def _run(describe: bool, export: bool = False) -> None:
    cfg = load_config()
    if describe:
        print(
            json.dumps(
                {
                    "source": cfg.app.llm.qdrant_collection_name(),
                    "destination": cfg.app.llm.qdrant_collection_name("default"),
                }
            )
        )
        return
    client = create_qdrant_client(
        cfg.env.qdrant_url, cfg.env.get_qdrant_api_key(), timeout=cfg.env.qdrant_timeout_s
    )
    try:
        result = (
            await export_legacy_vectors(client, cfg.app.llm)
            if export
            else await migrate_legacy_vectors(client, cfg.app.llm)
        )
        print(json.dumps(result))
    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument(
        "--export", action="store_true", help="Export legacy vectors as a base64 gzip archive"
    )
    args = parser.parse_args()
    asyncio.run(_run(args.describe, args.export))
