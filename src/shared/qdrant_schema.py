"""Qdrant schema, deterministic pure-Python sparse tokenizer, and hybrid RRF helpers.

Implements docs/contracts.md Section 4:
- Embedding-bound collection naming (`kb_{embedding_slug}_d{dimensions}`)
- Dense (Cosine) + Sparse (`Modifier.IDF`) hybrid collection setup & payload indexes
- Pure-Python RU/EN + code-identifier sparse tokenizer (zero ML dependencies)
- Atomic versioned upsert/cleanup helpers and hybrid RRF `query_points`
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from uuid import NAMESPACE_URL, UUID, uuid5

from qdrant_client import AsyncQdrantClient, models

from shared.contracts import (
    ChunkPayload,
    DocKind,
    HybridSearchResult,
    RoleModelConfig,
    SearchHit,
    SourceType,
)
from shared.logging import get_logger

__all__ = [
    "DENSE_VECTOR_NAME",
    "PAYLOAD_INDEXES",
    "SPARSE_VECTOR_NAME",
    "SPARSE_VOCAB_SIZE",
    "HybridSearchResult",
    "SearchHit",
    "build_chunk_point",
    "build_sparse_vector",
    "collection_name_for",
    "create_qdrant_client",
    "delete_doc_points",
    "delete_old_doc_versions",
    "ensure_collection",
    "hash_token",
    "hybrid_search",
    "make_point_id",
    "tokenize_for_sparse",
    "upsert_chunk_points",
]

logger = get_logger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
SPARSE_VOCAB_SIZE = 2_147_483_647  # 2^31 - 1 (fits signed & unsigned 32-bit int)

PAYLOAD_INDEXES: tuple[tuple[str, models.PayloadSchemaType], ...] = (
    ("kb_id", models.PayloadSchemaType.KEYWORD),
    ("source_id", models.PayloadSchemaType.KEYWORD),
    ("doc_id", models.PayloadSchemaType.KEYWORD),
    ("doc_version", models.PayloadSchemaType.INTEGER),
    ("section_id", models.PayloadSchemaType.KEYWORD),
    ("source_type", models.PayloadSchemaType.KEYWORD),
    ("doc_kind", models.PayloadSchemaType.KEYWORD),
)

# Captures words, Cyrillic/Latin tokens, snake_case, kebab-case, file paths, dotted paths
_SPAN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+(?:[_\-/.:][A-Za-zА-Яа-яЁё0-9]+)*")
_SEPARATOR_SPLIT_RE = re.compile(r"[_\-/.:]+")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-zа-яё])(?=[A-ZА-ЯЁ])|(?<=[A-ZА-ЯЁ])(?=[A-ZА-ЯЁ][a-zа-яё])")


def _normalize_token(token: str) -> str:
    return token.lower().replace("ё", "е")


def tokenize_for_sparse(text: str) -> list[str]:
    """Deterministically tokenize RU/EN prose and code identifiers for sparse BM25.

    Splits compound identifiers on `_`, `-`, `/`, `.`, `:` and `camelCase`/`PascalCase`
    boundaries while also retaining exact compound identifiers (e.g. `snake_case`,
    `kebab-case`, `getHTTPResponse`) so both sub-token recall and exact code lookup work.
    """
    tokens: list[str] = []
    for match in _SPAN_RE.finditer(text):
        span = match.group(0)
        segments = [seg for seg in _SEPARATOR_SPLIT_RE.split(span) if seg]

        for segment in segments:
            camel_parts = [part for part in _CAMEL_BOUNDARY_RE.split(segment) if part]
            if len(camel_parts) > 1:
                for part in camel_parts:
                    norm_part = _normalize_token(part)
                    if len(norm_part) >= 2:
                        tokens.append(norm_part)
                norm_seg = _normalize_token(segment)
                if len(norm_seg) >= 2:
                    tokens.append(norm_seg)
            else:
                norm_seg = _normalize_token(segment)
                if len(norm_seg) >= 2 or norm_seg.isdigit():
                    tokens.append(norm_seg)

        # Preserve exact identifier when compound uses `_` or `-` (without full path noise)
        if len(segments) > 1 and "/" not in span and ":" not in span:
            norm_span = _normalize_token(span)
            if 2 <= len(norm_span) <= 80:
                tokens.append(norm_span)

    return tokens


def hash_token(token: str) -> int:
    """Deterministically map a normalized token to `[0, 2^31 - 1)` using BLAKE2b."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % SPARSE_VOCAB_SIZE


def build_sparse_vector(text: str) -> models.SparseVector:
    """Build a sublinear TF (`1 + ln(tf)`) sparse vector for Qdrant `Modifier.IDF`."""
    tokens = tokenize_for_sparse(text)
    if not tokens:
        return models.SparseVector(indices=[], values=[])

    # Aggregate raw frequencies by hashed bucket to ensure strictly unique indices.
    bucket_counts: Counter[int] = Counter()
    for token in tokens:
        bucket_counts[hash_token(token)] += 1

    sorted_items = sorted(bucket_counts.items())
    indices = [idx for idx, _ in sorted_items]
    values = [1.0 + math.log(count) for _, count in sorted_items]
    return models.SparseVector(indices=indices, values=values)


def make_point_id(
    doc_id: str,
    doc_version: int,
    section_id: UUID | str,
    chunk_index: int,
) -> str:
    """Deterministic UUIDv5 point ID matching docs/contracts.md Section 4.3."""
    return str(uuid5(NAMESPACE_URL, f"{doc_id}:v{doc_version}:{section_id}:{chunk_index}"))


def collection_name_for(role_config: RoleModelConfig, kb_id: str | None = None) -> str:
    """Return the embedding-bound Qdrant collection name (`kb_{slug}_d{dims}`)."""
    return role_config.qdrant_collection_name(kb_id)


def create_qdrant_client(
    url: str,
    api_key: str | None = None,
    *,
    timeout: float = 30.0,
) -> AsyncQdrantClient:
    """Create an `AsyncQdrantClient` pointing at the configured Qdrant instance."""
    clean_key = api_key.strip() if api_key else None
    return AsyncQdrantClient(url=url, api_key=clean_key or None, timeout=timeout)


async def ensure_collection(
    client: AsyncQdrantClient,
    role_config: RoleModelConfig,
    *,
    kb_id: str | None = None,
) -> str:
    """Idempotently create the embedding-bound hybrid collection and payload indexes."""
    collection_name = collection_name_for(role_config, kb_id)
    dimensions = role_config.embedding.dimensions
    assert dimensions is not None

    exists = await client.collection_exists(collection_name)
    if not exists:
        logger.info(
            "Creating Qdrant hybrid collection",
            extra={"collection_name": collection_name, "dimensions": dimensions},
        )
        await client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=dimensions,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    for field_name, field_schema in PAYLOAD_INDEXES:
        await client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=field_schema,
            wait=True,
        )

    return collection_name


def build_chunk_point(
    payload: ChunkPayload,
    dense_vector: Sequence[float],
    *,
    sparse_vector: models.SparseVector | None = None,
) -> models.PointStruct:
    """Construct a versioned Qdrant `PointStruct` for a Child Chunk."""
    resolved_sparse = (
        sparse_vector if sparse_vector is not None else build_sparse_vector(payload.chunk_text)
    )
    point_id = make_point_id(
        doc_id=payload.doc_id,
        doc_version=payload.doc_version,
        section_id=payload.section_id,
        chunk_index=payload.chunk_index,
    )
    return models.PointStruct(
        id=point_id,
        vector={
            DENSE_VECTOR_NAME: [float(v) for v in dense_vector],
            SPARSE_VECTOR_NAME: resolved_sparse,
        },
        payload=payload.model_dump(mode="json"),
    )


async def upsert_chunk_points(
    client: AsyncQdrantClient,
    collection_name: str,
    points: Sequence[models.PointStruct],
    *,
    batch_size: int = 64,
) -> int:
    """Upsert child chunk points in batches with `wait=True` for atomic version commit."""
    if not points:
        return 0
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    total = 0
    for start in range(0, len(points), batch_size):
        batch = list(points[start : start + batch_size])
        await client.upsert(
            collection_name=collection_name,
            points=batch,
            wait=True,
        )
        total += len(batch)
    return total


async def delete_old_doc_versions(
    client: AsyncQdrantClient,
    collection_name: str,
    *,
    doc_id: str,
    keep_version: int,
) -> None:
    """Delete Qdrant points for `doc_id` older than `keep_version` (`wait=True`)."""
    doc_filter = models.Filter(
        must=[
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
            models.FieldCondition(key="doc_version", range=models.Range(lt=keep_version)),
        ]
    )
    await client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(filter=doc_filter),
        wait=True,
    )


async def delete_doc_points(
    client: AsyncQdrantClient,
    collection_name: str,
    *,
    doc_id: str,
) -> None:
    """Delete all Qdrant points belonging to `doc_id` (`wait=True`)."""
    doc_filter = models.Filter(
        must=[
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
        ]
    )
    await client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(filter=doc_filter),
        wait=True,
    )


def _build_search_filter(
    *,
    kb_id: str | None = None,
    source_type: SourceType | None = None,
    doc_kind: DocKind | None = None,
) -> models.Filter | None:
    conditions: list[models.Condition] = []
    if kb_id is not None:
        conditions.append(models.FieldCondition(key="kb_id", match=models.MatchValue(value=kb_id)))
    if source_type is not None:
        conditions.append(
            models.FieldCondition(
                key="source_type",
                match=models.MatchValue(value=source_type.value),
            )
        )
    if doc_kind is not None:
        conditions.append(
            models.FieldCondition(
                key="doc_kind",
                match=models.MatchValue(value=doc_kind.value),
            )
        )
    return models.Filter(must=conditions) if conditions else None


def _parse_hits(points: Sequence[models.ScoredPoint]) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for point in points:
        if not point.payload:
            continue
        hits.append(
            SearchHit(
                point_id=str(point.id),
                score=float(point.score),
                payload=ChunkPayload.model_validate(point.payload),
            )
        )
    return hits


async def hybrid_search(
    client: AsyncQdrantClient,
    collection_name: str,
    *,
    query_text: str,
    dense_vector: Sequence[float],
    dense_top_k: int = 20,
    sparse_top_k: int = 20,
    limit: int = 10,
    kb_id: str | None = None,
    source_type: SourceType | None = None,
    doc_kind: DocKind | None = None,
) -> HybridSearchResult:
    """Run hybrid dense + sparse BM25 RRF search plus absolute dense gate in 1 RTT.

    Implements docs/contracts.md v0.2 Section 4.4:
    - Non-empty sparse vector: executes `query_batch_points` with Query 0 (Hybrid RRF)
      and Query 1 (top-1 dense Cosine score with `with_payload=False`) in one round-trip.
    - Empty sparse vector: falls back to a single dense query (`top_rrf_score = 0.0`).
    """
    query_filter = _build_search_filter(kb_id=kb_id, source_type=source_type, doc_kind=doc_kind)
    dense_list = [float(v) for v in dense_vector]
    sparse_vec = build_sparse_vector(query_text)

    if sparse_vec.indices:
        responses = await client.query_batch_points(
            collection_name=collection_name,
            requests=[
                models.QueryRequest(
                    prefetch=[
                        models.Prefetch(
                            query=dense_list,
                            using=DENSE_VECTOR_NAME,
                            limit=dense_top_k,
                            filter=query_filter,
                        ),
                        models.Prefetch(
                            query=sparse_vec,
                            using=SPARSE_VECTOR_NAME,
                            limit=sparse_top_k,
                            filter=query_filter,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    filter=query_filter,
                    limit=limit,
                    with_payload=True,
                ),
                models.QueryRequest(
                    query=dense_list,
                    using=DENSE_VECTOR_NAME,
                    filter=query_filter,
                    limit=1,
                    with_payload=False,
                ),
            ],
        )
        rrf_response, dense_gate_response = responses[0], responses[1]
        hits = _parse_hits(rrf_response.points)
        top_dense_score = (
            float(dense_gate_response.points[0].score) if dense_gate_response.points else 0.0
        )
        top_rrf_score = hits[0].score if hits else 0.0
        return HybridSearchResult(
            hits=hits,
            top_dense_score=top_dense_score,
            top_rrf_score=top_rrf_score,
        )

    response = await client.query_points(
        collection_name=collection_name,
        query=dense_list,
        using=DENSE_VECTOR_NAME,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )
    hits = _parse_hits(response.points)
    top_dense_score = hits[0].score if hits else 0.0
    return HybridSearchResult(
        hits=hits,
        top_dense_score=top_dense_score,
        top_rrf_score=0.0,
    )
