"""Hybrid Parent-Child RAG pipeline for `tg-bot` (read-only Qdrant + Postgres)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient

from shared.config import RetrievalConfig
from shared.contracts import HybridSearchResult, RetrievedContext, SourceAttribution
from shared.llm import LLMClient, LLMUsage
from shared.logging import get_logger
from shared.qdrant_schema import hybrid_search
from tg_bot.prompts import (
    AnswerMode,
    PromptChatMessage,
    build_answer_messages,
    build_query_plan_messages,
)
from tg_bot.query_planner import QueryPlan, is_compound_question
from tg_bot.repository import ParentSectionRecord

logger = get_logger(__name__)

_CHARS_PER_TOKEN_ESTIMATE = 4


class SectionReader(Protocol):
    """Minimal read-only repository contract needed for parent section expansion."""

    async def fetch_parent_sections(
        self,
        section_ids: Sequence[UUID],
    ) -> list[ParentSectionRecord]: ...


class Citation(BaseModel):
    """Deduplicated source citation attached to a RAG answer."""

    model_config = ConfigDict(frozen=True)

    kb_id: str = "default"
    attribution: SourceAttribution | None = None
    doc_id: str
    section_id: UUID
    title: str
    heading_path: list[str] = Field(default_factory=list)
    source_url: str | None = None
    section_url: str | None = None

    @property
    def url(self) -> str | None:
        """Preferred clickable URL (section deep-link when available, else document URL)."""
        return self.section_url or self.source_url


class RetrievalResult(BaseModel):
    """Parent-expanded hybrid retrieval result with decoupled gating score."""

    model_config = ConfigDict(frozen=True)

    contexts: list[RetrievedContext] = Field(default_factory=list)
    top_dense_score: float = 0.0
    top_rrf_score: float = 0.0
    top_reranker_score: float | None = None
    gating_score: float = 0.0
    search_queries: list[str] = Field(default_factory=list)
    query_scores: list[float | None] = Field(default_factory=list)
    planning_usage: LLMUsage | None = None

    def planning_usage_dict(self) -> dict[str, Any]:
        return {"query_planning": self.planning_usage.model_dump()} if self.planning_usage else {}

    def scores_dict(self) -> dict[str, Any]:
        """Full score breakdown matching `docs/contracts.md` Section 4.4 (`audit_log.scores`)."""
        return {
            "dense": self.top_dense_score,
            "rrf": self.top_rrf_score,
            "reranker": self.top_reranker_score,
            "search_queries": self.search_queries,
            "query_scores": self.query_scores,
        }


class RAGAnswer(BaseModel):
    """Generated grounded Markdown answer with verified source citations and usage."""

    model_config = ConfigDict(frozen=True)

    answer_markdown: str
    citations: list[Citation] = Field(default_factory=list)
    contexts: list[RetrievedContext] = Field(default_factory=list)
    retrieval: RetrievalResult
    usage: LLMUsage


def _estimate_tokens(text: str, reported_tokens: int | None = None) -> int:
    if reported_tokens is not None and reported_tokens > 0:
        return reported_tokens
    return max(1, len(text) // _CHARS_PER_TOKEN_ESTIMATE)


def _trim_contexts_to_budget(
    sections: Sequence[tuple[ParentSectionRecord, float]],
    *,
    max_context_tokens: int,
) -> list[RetrievedContext]:
    """Build `RetrievedContext` list within `max_context_tokens`, preserving rank order."""
    if not sections or max_context_tokens <= 0:
        return []

    selected: list[RetrievedContext] = []
    used_tokens = 0

    for idx, (sec, score) in enumerate(sections):
        sec_tokens = _estimate_tokens(sec.content, sec.token_count)
        content = sec.content

        if used_tokens + sec_tokens > max_context_tokens:
            if idx == 0:
                max_chars = max(256, max_context_tokens * _CHARS_PER_TOKEN_ESTIMATE)
                content = f"{sec.content[:max_chars].rstrip()}\n…[обрезано по лимиту контекста]"
            else:
                remaining_tokens = max_context_tokens - used_tokens
                if remaining_tokens < 200:
                    break
                max_chars = remaining_tokens * _CHARS_PER_TOKEN_ESTIMATE
                content = f"{sec.content[:max_chars].rstrip()}\n…[обрезано по лимиту контекста]"
                selected.append(
                    RetrievedContext(
                        kb_id=sec.kb_id,
                        attribution=sec.attribution,
                        doc_id=sec.doc_id,
                        section_id=sec.section_id,
                        title=sec.title,
                        doc_kind=sec.doc_kind,
                        heading_path=list(sec.heading_path),
                        source_url=sec.source_url,
                        section_url=sec.section_url,
                        content=content,
                        code_summary=sec.code_summary,
                        score=score,
                    )
                )
                break

        selected.append(
            RetrievedContext(
                kb_id=sec.kb_id,
                attribution=sec.attribution,
                doc_id=sec.doc_id,
                section_id=sec.section_id,
                title=sec.title,
                doc_kind=sec.doc_kind,
                heading_path=list(sec.heading_path),
                source_url=sec.source_url,
                section_url=sec.section_url,
                content=content,
                code_summary=sec.code_summary,
                score=score,
            )
        )
        used_tokens += sec_tokens

    return selected


def build_citations(contexts: Sequence[RetrievedContext]) -> list[Citation]:
    """Extract unique source citations preserving rank order."""
    seen: set[tuple[str, UUID]] = set()
    citations: list[Citation] = []
    for ctx in contexts:
        key = (ctx.doc_id, ctx.section_id)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                kb_id=ctx.kb_id,
                attribution=ctx.attribution,
                doc_id=ctx.doc_id,
                section_id=ctx.section_id,
                title=ctx.title,
                heading_path=list(ctx.heading_path),
                source_url=ctx.source_url,
                section_url=ctx.section_url,
            )
        )
    return citations


def _rerank_document_text(
    section: ParentSectionRecord, best_chunk: str | None, *, max_chars: int
) -> str:
    heading = " › ".join(section.heading_path) if section.heading_path else ""
    prefix = f"{section.title} | {heading}\n" if heading else f"{section.title}\n"
    body = section.code_summary or best_chunk or section.content
    return f"{prefix}{body}"[:max_chars]


def _merge_context_groups(
    groups: Sequence[Sequence[RetrievedContext]],
    *,
    limit: int,
    max_context_tokens: int,
) -> list[RetrievedContext]:
    """Round-robin parent contexts, deduplicate and enforce one shared token budget."""
    ordered: list[RetrievedContext] = []
    seen: set[UUID] = set()
    for index in range(max((len(group) for group in groups), default=0)):
        for group in groups:
            if index < len(group) and group[index].section_id not in seen:
                ordered.append(group[index])
                seen.add(group[index].section_id)
    selected = []
    remaining = max_context_tokens
    candidates = ordered[:limit]
    for index, ctx in enumerate(candidates):
        # Reserve space for every facet instead of letting the first long parent
        # consume the budget. Unused space is available to subsequent parents.
        allowance = remaining // (len(candidates) - index)
        if allowance <= 0:
            break
        tokens = _estimate_tokens(ctx.content)
        if tokens > allowance:
            selected.append(
                ctx.model_copy(
                    update={"content": ctx.content[: allowance * _CHARS_PER_TOKEN_ESTIMATE]}
                )
            )
            remaining -= allowance
        else:
            selected.append(ctx)
            remaining -= tokens
    return selected


class RAGPipeline:
    """Read-only hybrid search, parent expansion, and grounded answer generation."""

    def __init__(
        self,
        *,
        qdrant: AsyncQdrantClient,
        collection_name: str,
        llm: LLMClient,
        repository: SectionReader,
        retrieval_config: RetrievalConfig,
        max_context_tokens: int | None = None,
        kb_id: str = "default",
    ) -> None:
        self.kb_id = kb_id
        self._qdrant = qdrant
        self._collection_name = collection_name
        self._llm = llm
        self._repository = repository
        self._retrieval_config = retrieval_config
        self._max_context_tokens = (
            max_context_tokens
            if max_context_tokens is not None
            else retrieval_config.max_context_tokens
        )

    async def _run_hybrid_search(
        self,
        query: str,
        dense_vector: Sequence[float] | None = None,
    ) -> HybridSearchResult:
        if dense_vector is None:
            vectors = await self._llm.embed_texts([query])
            if not vectors:
                return HybridSearchResult()
            dense_vector = vectors[0]

        cfg = self._retrieval_config
        candidate_limit = max(cfg.final_top_n * 3, cfg.dense_top_k)
        return await hybrid_search(
            self._qdrant,
            self._collection_name,
            kb_id=self.kb_id,
            query_text=query,
            dense_vector=dense_vector,
            dense_top_k=cfg.dense_top_k,
            sparse_top_k=cfg.sparse_top_k,
            limit=candidate_limit,
        )

    def is_relevant(self, result: RetrievalResult) -> bool:
        """Use the same absolute relevance gate for direct and passive requests."""
        return (
            bool(result.contexts)
            and result.gating_score >= self._retrieval_config.min_retrieval_score
        )

    async def retrieve(
        self,
        query: str,
        *,
        recent_messages: Sequence[PromptChatMessage] = (),
    ) -> RetrievalResult:
        """Search first, then optionally expand a relevant compound question.

        No planning chat call is made for simple questions or an irrelevant initial
        result. Expanded queries are embedded in one batch. Balanced parent merging
        prevents the first clause/object from taking all of the context slots.
        """
        original = await self._retrieve_single(query)
        cfg = self._retrieval_config
        if not (
            cfg.decompose_questions
            and cfg.final_top_n >= 2
            and is_compound_question(query)
            and self.is_relevant(original)
        ):
            return original
        usage = None
        try:
            limit = min(cfg.max_subqueries, cfg.final_top_n)
            planned = await self._llm.generate_structured_with_usage(
                "triage",
                build_query_plan_messages(
                    query,
                    recent_messages,
                    max_queries=limit,
                    max_history_message_chars=cfg.history_message_max_chars,
                ),
                QueryPlan,
                max_tokens=cfg.query_plan_max_tokens,
                max_parse_retries=cfg.query_plan_parse_retries,
            )
            usage = planned.usage
            queries = list(dict.fromkeys(planned.value.queries))[:limit]
            if len(queries) < 2:
                return original.model_copy(update={"planning_usage": usage})
            vectors = await self._llm.embed_texts(queries)
            if len(vectors) != len(queries):
                raise ValueError("Missing embeddings for planned queries")
            results = await asyncio.gather(
                *(
                    self._retrieve_single(q, dense_vector=v)
                    for q, v in zip(queries, vectors, strict=True)
                ),
                return_exceptions=True,
            )
        except Exception as error:
            logger.warning(
                "Compound search planning failed; using original retrieval",
                extra={"error_type": type(error).__name__},
            )
            return original.model_copy(update={"planning_usage": usage})

        usable = [
            result
            for result in results
            if isinstance(result, RetrievalResult) and self.is_relevant(result)
        ]
        # Subqueries get first choice, one slot each; original retrieval fills gaps.
        contexts = _merge_context_groups(
            [result.contexts for result in usable] + [original.contexts],
            limit=cfg.final_top_n,
            max_context_tokens=self._max_context_tokens,
        )
        all_results = [original, *usable]
        return RetrievalResult(
            contexts=contexts,
            top_dense_score=max(result.top_dense_score for result in all_results),
            top_rrf_score=max(result.top_rrf_score for result in all_results),
            top_reranker_score=max(
                (
                    result.top_reranker_score
                    for result in all_results
                    if result.top_reranker_score is not None
                ),
                default=None,
            ),
            gating_score=max(result.gating_score for result in all_results),
            search_queries=[query, *queries],
            query_scores=[
                original.gating_score,
                *(
                    result.gating_score if isinstance(result, RetrievalResult) else None
                    for result in results
                ),
            ],
            planning_usage=usage,
        )

    async def _retrieve_single(
        self,
        query: str,
        *,
        dense_vector: Sequence[float] | None = None,
    ) -> RetrievalResult:
        """Execute hybrid RRF search, expand active parent sections, and compute gating score.

        Gating score contract (`docs/contracts.md` v0.2 Section 4.4):
        - Never compares `min_retrieval_score` against RRF rank score.
        - Uses `top_reranker_score` when `reranker_enabled` is True (and reranker is configured),
          otherwise uses `top_dense_score` (absolute Cosine similarity).
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            return RetrievalResult()

        search_result = await self._run_hybrid_search(cleaned_query, dense_vector)
        cfg = self._retrieval_config

        if not search_result.hits:
            return RetrievalResult(
                contexts=[],
                top_dense_score=search_result.top_dense_score,
                top_rrf_score=search_result.top_rrf_score,
                top_reranker_score=None,
                gating_score=0.0 if cfg.reranker_enabled else search_result.top_dense_score,
            )

        # Deduplicate child hits to unique parent section_ids preserving hybrid rank order.
        ordered_section_ids: list[UUID] = []
        hit_score_by_section: dict[UUID, float] = {}
        best_chunk_by_section: dict[UUID, str] = {}

        for hit in search_result.hits:
            if hit.payload.kb_id != self.kb_id:
                continue
            sid = hit.payload.section_id
            if sid not in hit_score_by_section:
                ordered_section_ids.append(sid)
                hit_score_by_section[sid] = hit.score
                best_chunk_by_section[sid] = hit.payload.chunk_text

        active_sections = await self._repository.fetch_parent_sections(ordered_section_ids)
        active_sections = [sec for sec in active_sections if sec.kb_id == self.kb_id]
        if not active_sections:
            return RetrievalResult(
                contexts=[],
                top_dense_score=search_result.top_dense_score,
                top_rrf_score=search_result.top_rrf_score,
                top_reranker_score=None,
                gating_score=0.0 if cfg.reranker_enabled else search_result.top_dense_score,
            )

        top_reranker_score: float | None = None
        ranked_sections: list[tuple[ParentSectionRecord, float]]

        if cfg.reranker_enabled:
            if self._llm.has_reranker:
                docs = [
                    _rerank_document_text(
                        sec,
                        best_chunk_by_section.get(sec.section_id),
                        max_chars=cfg.rerank_document_max_chars,
                    )
                    for sec in active_sections
                ]
                reranked = await self._llm.rerank(
                    cleaned_query,
                    docs,
                    top_n=cfg.final_top_n,
                )
                ranked_sections = [
                    (active_sections[item.index], item.score)
                    for item in reranked
                    if 0 <= item.index < len(active_sections)
                ]
                top_reranker_score = ranked_sections[0][1] if ranked_sections else 0.0
                gating_score = top_reranker_score
            else:
                logger.warning(
                    "retrieval.reranker_enabled is True but llm.reranker is not configured; "
                    "falling back to top_dense_score gating"
                )
                ranked_sections = [
                    (sec, hit_score_by_section.get(sec.section_id, 0.0))
                    for sec in active_sections[: cfg.final_top_n]
                ]
                gating_score = search_result.top_dense_score
        else:
            ranked_sections = [
                (sec, hit_score_by_section.get(sec.section_id, 0.0))
                for sec in active_sections[: cfg.final_top_n]
            ]
            gating_score = search_result.top_dense_score

        contexts = _trim_contexts_to_budget(
            ranked_sections,
            max_context_tokens=self._max_context_tokens,
        )
        return RetrievalResult(
            contexts=contexts,
            top_dense_score=search_result.top_dense_score,
            top_rrf_score=search_result.top_rrf_score,
            top_reranker_score=top_reranker_score,
            gating_score=gating_score,
        )

    async def fetch_contexts_by_section_ids(
        self,
        section_ids: Sequence[UUID],
        *,
        default_score: float = 0.0,
    ) -> list[RetrievedContext]:
        """Re-fetch active parent sections from Postgres (e.g. at T+5m before answering)."""
        if not section_ids:
            return []

        active_sections = await self._repository.fetch_parent_sections(section_ids)
        active_sections = [sec for sec in active_sections if sec.kb_id == self.kb_id]
        if not active_sections:
            return []

        ranked = [
            (sec, default_score) for sec in active_sections[: self._retrieval_config.final_top_n]
        ]
        return _trim_contexts_to_budget(ranked, max_context_tokens=self._max_context_tokens)

    async def generate_answer(
        self,
        question: str,
        contexts: Sequence[RetrievedContext],
        *,
        retrieval: RetrievalResult | None = None,
        recent_messages: Sequence[PromptChatMessage] = (),
        mode: AnswerMode = "fast",
    ) -> RAGAnswer:
        """Synthesize a strictly grounded Markdown answer with verified citations."""
        if any(ctx.kb_id != self.kb_id for ctx in contexts):
            raise ValueError("Cannot generate an answer using foreign knowledge base context")
        messages = build_answer_messages(
            question,
            contexts,
            recent_messages=recent_messages,
            mode=mode,
            max_history_message_chars=self._retrieval_config.history_message_max_chars,
        )
        llm_result = await self._llm.generate_text_with_usage("answer", messages)
        citations = build_citations(contexts)
        resolved_retrieval = retrieval or RetrievalResult(contexts=list(contexts))
        return RAGAnswer(
            answer_markdown=llm_result.value,
            citations=citations,
            contexts=list(contexts),
            retrieval=resolved_retrieval,
            usage=llm_result.usage,
        )

    async def answer_question(
        self,
        query: str,
        *,
        recent_messages: Sequence[PromptChatMessage] = (),
        mode: AnswerMode = "fast",
    ) -> RAGAnswer | None:
        """End-to-end retrieve + answer helper (returns `None` when no active context matches)."""
        retrieval = await self.retrieve(query)
        if not self.is_relevant(retrieval):
            return None
        return await self.generate_answer(
            query,
            retrieval.contexts,
            retrieval=retrieval,
            recent_messages=recent_messages,
            mode=mode,
        )
