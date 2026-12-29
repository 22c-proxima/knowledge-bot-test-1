"""Periodic and one-shot sync orchestration for KnowledgeSource plugins."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from shared.config import SourcesConfig
from shared.contracts import (
    GDriveAuthMode,
    GDriveSourceConfig,
    KnowledgeSource,
    LocalMarkdownSourceConfig,
    MediaWikiSourceConfig,
    SourceType,
)
from shared.logging import get_logger
from syncer.repository import SyncerRepository
from syncer.sources.gdrive import GoogleDriveSource
from syncer.sources.gdrive_public import PublicGoogleDriveSource
from syncer.sources.local_md import LocalMarkdownSource
from syncer.sources.mediawiki import MediaWikiSource

logger = get_logger(__name__)


@dataclass(slots=True)
class SourceSyncStats:
    """Per-source-type counters for a single sync cycle."""

    source_type: SourceType
    kb_id: str = "default"
    source_id: str = "default"
    seen: int = 0
    inserted: int = 0
    updated: int = 0
    revived: int = 0
    unchanged: int = 0
    deleted: int = 0
    errors: int = 0
    deletion_reconciled: bool = False


@dataclass(frozen=True, slots=True)
class SyncCycleSummary:
    """Aggregated outcome of one full sync cycle across all enabled sources."""

    by_source_type: dict[str, SourceSyncStats]
    duration_ms: int

    @property
    def total_errors(self) -> int:
        return sum(stat.errors for stat in self.by_source_type.values())


def build_sources(sources_config: SourcesConfig) -> list[KnowledgeSource]:
    """Instantiate all enabled KnowledgeSource plugins from `SourcesConfig`."""
    sources: list[KnowledgeSource] = []
    for source_cfg in sources_config.enabled:
        if isinstance(source_cfg, LocalMarkdownSourceConfig):
            sources.append(
                LocalMarkdownSource(
                    source_cfg,
                    code_extensions=sources_config.code_extensions,
                    max_code_bytes=sources_config.max_code_bytes,
                    max_markdown_bytes=source_cfg.max_markdown_bytes,
                    ignore_patterns=source_cfg.ignore_patterns,
                )
            )
        elif isinstance(source_cfg, GDriveSourceConfig):
            source_class = (
                PublicGoogleDriveSource
                if source_cfg.auth_mode == GDriveAuthMode.PUBLIC
                else GoogleDriveSource
            )
            sources.append(
                source_class(
                    source_cfg,
                    code_extensions=sources_config.code_extensions,
                    max_code_bytes=sources_config.max_code_bytes,
                )
            )
        elif isinstance(source_cfg, MediaWikiSourceConfig):
            sources.append(MediaWikiSource(source_cfg))
        else:
            raise TypeError(f"Unsupported source configuration: {source_cfg!r}")
    return sources


async def _wait_or_stop(stop_event: asyncio.Event, timeout: float) -> bool:
    """Wait up to `timeout` seconds; return True if `stop_event` was triggered."""
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=timeout)
        return True
    except TimeoutError:
        return False


class SyncerRunner:
    """Coordinates periodic or one-shot ingestion across configured KnowledgeSources."""

    def __init__(
        self,
        repository: SyncerRepository,
        sources: Sequence[KnowledgeSource],
        *,
        poll_interval_seconds: int = 300,
    ) -> None:
        self._repository = repository
        self._sources = list(sources)
        self._poll_interval_seconds = poll_interval_seconds

    async def run_once(self) -> SyncCycleSummary:
        """Execute a single ingestion & deletion-reconciliation pass for all sources."""
        started = time.monotonic()
        grouped: dict[tuple[str, SourceType, str], list[KnowledgeSource]] = defaultdict(list)
        for source in self._sources:
            grouped[(source.kb_id, source.source_type, source.source_id)].append(source)

        if not grouped:
            logger.warning("No knowledge sources are enabled in configuration")

        results: dict[str, SourceSyncStats] = {}

        for (kb_id, source_type, source_id), type_sources in grouped.items():
            repository = self._repository.for_kb(kb_id)
            stats = SourceSyncStats(source_type=source_type, kb_id=kb_id, source_id=source_id)
            seen_doc_ids: set[str] = set()
            listing_failed = False

            for source in type_sources:
                try:
                    async for doc in source.list_documents():
                        if (doc.kb_id, doc.source_type, doc.source_id) != (
                            kb_id,
                            source_type,
                            source_id,
                        ):
                            raise ValueError(
                                "Source returned a document outside its declared scope"
                            )
                        seen_doc_ids.add(doc.doc_id)
                        stats.seen += 1
                        try:
                            outcome = await repository.upsert_document(doc)
                        except Exception:
                            stats.errors += 1
                            logger.exception(
                                "Failed to upsert normalized document",
                                extra={
                                    "source_type": source_type.value,
                                    "doc_id": doc.doc_id,
                                },
                            )
                            continue

                        if outcome.action == "inserted":
                            stats.inserted += 1
                        elif outcome.action == "updated":
                            stats.updated += 1
                        elif outcome.action == "revived":
                            stats.revived += 1
                        else:
                            stats.unchanged += 1
                except asyncio.CancelledError:
                    raise
                except Exception:
                    listing_failed = True
                    stats.errors += 1
                    logger.exception(
                        "Knowledge source listing failed; skipping deletion reconciliation",
                        extra={"source_type": source_type.value},
                    )

            # Reconcile deletions ONLY when every source of this `source_type` completed
            # listing cleanly so transient outages never wipe active documents.
            can_reconcile = all(
                getattr(source, "supports_deletion_reconciliation", True) for source in type_sources
            )
            if not listing_failed and stats.errors == 0 and can_reconcile:
                try:
                    deleted = await repository.mark_deleted_missing(
                        source_type,
                        seen_doc_ids,
                        source_id=source_id,
                    )
                    stats.deleted = len(deleted)
                    stats.deletion_reconciled = True
                except asyncio.CancelledError:
                    raise
                except Exception:
                    stats.errors += 1
                    logger.exception(
                        "Failed to reconcile deletions for source_type",
                        extra={"source_type": source_type.value},
                    )

            results[f"{kb_id}/{source_type.value}/{source_id}"] = stats
            logger.info(
                "Completed sync pass for source_type",
                extra={
                    "source_type": source_type.value,
                    "seen": stats.seen,
                    "inserted": stats.inserted,
                    "updated": stats.updated,
                    "revived": stats.revived,
                    "unchanged": stats.unchanged,
                    "deleted": stats.deleted,
                    "errors": stats.errors,
                    "deletion_reconciled": stats.deletion_reconciled,
                    "deletion_reconciliation_supported": can_reconcile,
                },
            )

        duration_ms = int((time.monotonic() - started) * 1000)
        summary = SyncCycleSummary(by_source_type=results, duration_ms=duration_ms)
        logger.info(
            "Sync cycle finished",
            extra={
                "source_scopes": list(results),
                "total_errors": summary.total_errors,
                "duration_ms": duration_ms,
            },
        )
        return summary

    async def run_forever(self, stop_event: asyncio.Event) -> None:
        """Run periodic sync cycles until `stop_event` is set."""
        logger.info(
            "Starting syncer periodic loop",
            extra={
                "poll_interval_seconds": self._poll_interval_seconds,
                "enabled_sources": len(self._sources),
            },
        )

        while not stop_event.is_set():
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error during syncer cycle")

            if await _wait_or_stop(stop_event, float(self._poll_interval_seconds)):
                break

        logger.info("Syncer periodic loop stopped gracefully")
