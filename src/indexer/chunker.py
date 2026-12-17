"""Structure-aware Parent-Child chunker for Markdown documents and source code files."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from urllib.parse import urldefrag
from uuid import NAMESPACE_URL, UUID, uuid5

from shared.config import ChunkingConfig
from shared.contracts import (
    ChunkPayload,
    DocKind,
    SectionRecord,
    SourceType,
)

_HEADING_RE = re.compile(r"^[ \t]{0,3}(#{1,4})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_EXPLICIT_ANCHOR_RE = re.compile(r"\s*\{#([A-Za-z0-9._:-]+)\}\s*$")
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
_TABLE_SEP_RE = re.compile(
    r"^[ \t]*\|?(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*:?-{3,}:?[ \t]*\|?[ \t]*$"
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_INLINE_FORMATTING_RE = re.compile(r"[`*_~]+")
_SLUG_INVALID_RE = re.compile(r"[^\w\s-]", flags=re.UNICODE)
_SLUG_SPACE_RE = re.compile(r"[-\s]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Top-level declaration boundaries for splitting oversized code files cleanly.
_CODE_BOUNDARY_RE = re.compile(
    r"^(?:async\s+def\s+|def\s+|class\s+|func\s+|function\s+|export\s+|"
    r"pub\s+(?:async\s+)?fn\s+|fn\s+|struct\s+|enum\s+|impl\s+|interface\s+|"
    r"type\s+\w+\s*=|CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|FUNCTION|INDEX)\b)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    """Output of Parent-Child chunking ready for PostgreSQL and Qdrant writes."""

    sections: list[SectionRecord]
    chunks: list[ChunkPayload]


@dataclass(frozen=True, slots=True)
class _MdBlock:
    kind: Literal["heading", "code", "table", "prose"]
    text: str
    heading_level: int = 0
    heading_text: str = ""
    explicit_anchor: str | None = None


@dataclass(frozen=True, slots=True)
class _RawSection:
    heading_path: list[str]
    heading_anchor: str | None
    blocks: list[_MdBlock]


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator tuned for mixed Russian/English prose and code."""
    if not text:
        return 0
    cyrillic = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
    other = len(text) - cyrillic
    return max(1, math.ceil(cyrillic / 2.2 + other / 3.8))


def make_section_id(doc_id: str, doc_version: int, section_order: int) -> UUID:
    """Deterministic UUIDv5 for a Parent section so retries overwrite idempotently."""
    return uuid5(NAMESPACE_URL, f"{doc_id}:v{doc_version}:section:{section_order}")


def _clean_heading_text(raw_heading: str) -> tuple[str, str | None]:
    explicit: str | None = None
    match = _EXPLICIT_ANCHOR_RE.search(raw_heading)
    if match:
        explicit = match.group(1).strip()
        raw_heading = raw_heading[: match.start()].strip()

    cleaned = _MD_LINK_RE.sub(r"\1", raw_heading)
    cleaned = _INLINE_FORMATTING_RE.sub("", cleaned).strip()
    return cleaned, explicit


def make_heading_anchor(heading_text: str) -> str:
    """Generate a URL-friendly slug preserving Latin and Cyrillic characters."""
    cleaned = _MD_LINK_RE.sub(r"\1", heading_text)
    cleaned = _INLINE_FORMATTING_RE.sub("", cleaned).strip().lower()
    cleaned = _SLUG_INVALID_RE.sub("", cleaned)
    cleaned = _SLUG_SPACE_RE.sub("-", cleaned).strip("-")
    return cleaned or "section"


def build_section_url(
    source_url: str | None,
    heading_anchor: str | None,
    *,
    source_type: SourceType,
) -> str | None:
    """Construct a deep link to a document section when supported by the source URL."""
    if not source_url:
        return None
    if not heading_anchor:
        return source_url

    base_url, _ = urldefrag(source_url)
    if source_type == SourceType.GDRIVE:
        # Google Docs deep links use `#heading=h.<id>`. If we extracted an explicit
        # Google Docs heading ID, attach it; otherwise preserve the document URL cleanly.
        if heading_anchor.startswith("h."):
            return f"{base_url}#heading={heading_anchor}"
        return source_url

    return f"{base_url}#{heading_anchor}"


def format_chunk_breadcrumb(heading_path: Sequence[str], title: str) -> str:
    """Render concise human-readable breadcrumb stored in `ChunkPayload.breadcrumb`."""
    if heading_path:
        return " > ".join(heading_path)
    return title


def format_chunk_prefix(
    title: str,
    heading_path: Sequence[str],
    source_modified_at: datetime | None,
) -> str:
    """Render the mandatory child-chunk contextual breadcrumb prefix."""
    path_str = " > ".join(heading_path) if heading_path else title
    date_str = source_modified_at.strftime("%Y-%m-%d") if source_modified_at else "n/a"
    return f"[Документ: {title} | Раздел: {path_str} | Обновлён: {date_str}]\n"


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and "|" in stripped


def _parse_markdown_blocks(text: str) -> list[_MdBlock]:
    """Parse cleaned Markdown into atomic blocks (headings, code fences, tables, prose)."""
    lines = text.split("\n")
    blocks: list[_MdBlock] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        # 1. Fenced code block
        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            fence_lines = [line]
            i += 1
            while i < n:
                cur = lines[i]
                fence_lines.append(cur)
                i += 1
                close_match = _FENCE_OPEN_RE.match(cur)
                if (
                    close_match
                    and close_match.group(1)[0] == fence_char
                    and len(close_match.group(1)) >= fence_len
                    and cur.strip() == close_match.group(1)
                ):
                    break
            blocks.append(_MdBlock(kind="code", text="\n".join(fence_lines)))
            continue

        # 2. ATX Heading (# .. ####)
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            clean_text, explicit_anchor = _clean_heading_text(heading_match.group(2).strip())
            if clean_text:
                blocks.append(
                    _MdBlock(
                        kind="heading",
                        text=f"{'#' * level} {clean_text}",
                        heading_level=level,
                        heading_text=clean_text,
                        explicit_anchor=explicit_anchor,
                    )
                )
            i += 1
            continue

        # 3. Markdown Table (header row + separator row + body rows)
        if i + 1 < n and _is_table_line(line) and _TABLE_SEP_RE.match(lines[i + 1]):
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < n and _is_table_line(lines[i]):
                if _FENCE_OPEN_RE.match(lines[i]) or _HEADING_RE.match(lines[i]):
                    break
                table_lines.append(lines[i])
                i += 1
            blocks.append(_MdBlock(kind="table", text="\n".join(table_lines)))
            continue

        # 4. Prose / list / blockquote paragraph until blank line or structural block
        prose_lines = [line]
        i += 1
        while i < n:
            cur = lines[i]
            if not cur.strip():
                break
            if _FENCE_OPEN_RE.match(cur) or _HEADING_RE.match(cur):
                break
            if i + 1 < n and _is_table_line(cur) and _TABLE_SEP_RE.match(lines[i + 1]):
                break
            prose_lines.append(cur)
            i += 1
        blocks.append(_MdBlock(kind="prose", text="\n".join(prose_lines)))

    return blocks


def _split_oversized_code_block(block_text: str, max_tokens: int) -> list[str]:
    """Split an oversized fenced code block on line boundaries, preserving valid fences."""
    lines = block_text.split("\n")
    if len(lines) <= 2:
        return [block_text]

    opening_fence = lines[0]
    has_closing = bool(_FENCE_OPEN_RE.match(lines[-1]))
    closing_fence = lines[-1] if has_closing else "```"
    body_lines = lines[1:-1] if has_closing else lines[1:]

    fence_overhead = estimate_tokens(f"{opening_fence}\n\n{closing_fence}")
    budget = max(32, max_tokens - fence_overhead)

    parts: list[str] = []
    cur_lines: list[str] = []
    cur_tokens = 0

    for line in body_lines:
        line_tokens = estimate_tokens(line)
        if cur_lines and cur_tokens + line_tokens > budget:
            parts.append(f"{opening_fence}\n" + "\n".join(cur_lines) + f"\n{closing_fence}")
            cur_lines = [line]
            cur_tokens = line_tokens
        else:
            cur_lines.append(line)
            cur_tokens += line_tokens

    if cur_lines:
        parts.append(f"{opening_fence}\n" + "\n".join(cur_lines) + f"\n{closing_fence}")

    return parts or [block_text]


def _split_oversized_table(table_text: str, max_tokens: int) -> list[str]:
    """Split an oversized Markdown table between rows while repeating its header."""
    lines = table_text.split("\n")
    if len(lines) <= 2:
        return [table_text]

    header = lines[:2]
    header_tokens = estimate_tokens("\n".join(header))
    rows = lines[2:]
    budget = max(32, max_tokens - header_tokens)

    parts: list[str] = []
    cur_rows: list[str] = []
    cur_tokens = 0

    for row in rows:
        row_tokens = estimate_tokens(row)
        if cur_rows and cur_tokens + row_tokens > budget:
            parts.append("\n".join([*header, *cur_rows]))
            cur_rows = [row]
            cur_tokens = row_tokens
        else:
            cur_rows.append(row)
            cur_tokens += row_tokens

    if cur_rows:
        parts.append("\n".join([*header, *cur_rows]))

    return parts or [table_text]


def _split_oversized_prose(prose_text: str, target_tokens: int, max_tokens: int) -> list[str]:
    """Split a long prose block by line, sentence, or word boundaries."""
    if estimate_tokens(prose_text) <= max_tokens:
        return [prose_text]

    # Prefer splitting by lines if multiline (e.g. long bullet list)
    raw_units = prose_text.split("\n")
    if len(raw_units) == 1:
        raw_units = _SENTENCE_SPLIT_RE.split(prose_text)

    units: list[str] = []
    for unit in raw_units:
        if estimate_tokens(unit) <= max_tokens:
            units.append(unit)
        else:
            # Hard fallback: split very long single sentence/token run on whitespace
            words = unit.split()
            buf: list[str] = []
            for word in words:
                candidate = " ".join([*buf, word]) if buf else word
                if buf and estimate_tokens(candidate) > target_tokens:
                    units.append(" ".join(buf))
                    buf = [word]
                else:
                    buf.append(word)
            if buf:
                units.append(" ".join(buf))

    sep = "\n" if "\n" in prose_text else " "
    parts: list[str] = []
    current: list[str] = []
    for unit in units:
        candidate = sep.join([*current, unit]) if current else unit
        if current and estimate_tokens(candidate) > target_tokens:
            parts.append(sep.join(current))
            current = [unit]
        else:
            current.append(unit)
    if current:
        parts.append(sep.join(current))

    return parts or [prose_text]


def _expand_oversized_block(
    block: _MdBlock,
    *,
    target_tokens: int,
    max_tokens: int,
) -> list[_MdBlock]:
    """Break an individual block only when it exceeds `max_tokens`."""
    if estimate_tokens(block.text) <= max_tokens:
        return [block]

    if block.kind == "code":
        return [
            _MdBlock(kind="code", text=part)
            for part in _split_oversized_code_block(block.text, max_tokens)
        ]
    if block.kind == "table":
        return [
            _MdBlock(kind="table", text=part)
            for part in _split_oversized_table(block.text, max_tokens)
        ]
    return [
        _MdBlock(kind="prose", text=part)
        for part in _split_oversized_prose(block.text, target_tokens, max_tokens)
    ]


def _group_blocks_into_raw_sections(blocks: Sequence[_MdBlock]) -> list[_RawSection]:
    """Build logical heading-scoped sections preserving the `#`..`####` hierarchy."""
    heading_stack: list[tuple[int, str]] = []
    used_anchors: dict[str, int] = {}

    sections: list[_RawSection] = []
    current_path: list[str] = []
    current_anchor: str | None = None
    current_blocks: list[_MdBlock] = []

    def _dedup_anchor(base: str) -> str:
        count = used_anchors.get(base, 0)
        used_anchors[base] = count + 1
        return base if count == 0 else f"{base}-{count}"

    def _flush_if_has_body() -> None:
        if any(b.kind != "heading" for b in current_blocks):
            sections.append(
                _RawSection(
                    heading_path=list(current_path),
                    heading_anchor=current_anchor,
                    blocks=list(current_blocks),
                )
            )

    for block in blocks:
        if block.kind == "heading":
            _flush_if_has_body()
            while heading_stack and heading_stack[-1][0] >= block.heading_level:
                heading_stack.pop()
            heading_stack.append((block.heading_level, block.heading_text))
            current_path = [text for _, text in heading_stack]

            current_anchor = (
                block.explicit_anchor
                if block.explicit_anchor
                else _dedup_anchor(make_heading_anchor(block.heading_text))
            )

            current_blocks = [block]
        else:
            current_blocks.append(block)

    _flush_if_has_body()

    # Fallback: document containing only headings with no body text
    if not sections and current_blocks:
        sections.append(
            _RawSection(
                heading_path=list(current_path),
                heading_anchor=current_anchor,
                blocks=list(current_blocks),
            )
        )

    return sections


def _split_section_to_parents(
    raw_section: _RawSection,
    cfg: ChunkingConfig,
) -> list[tuple[list[str], str | None, list[_MdBlock]]]:
    """Split an oversized Markdown section into Parent sections respecting block boundaries."""
    expanded: list[_MdBlock] = []
    for block in raw_section.blocks:
        expanded.extend(
            _expand_oversized_block(
                block,
                target_tokens=cfg.parent_target_tokens,
                max_tokens=cfg.parent_max_tokens,
            )
        )

    heading_block = expanded[0] if expanded and expanded[0].kind == "heading" else None
    body_blocks = expanded[1:] if heading_block is not None else expanded

    if not body_blocks:
        return [(raw_section.heading_path, raw_section.heading_anchor, expanded)]

    parents: list[tuple[list[str], str | None, list[_MdBlock]]] = []
    cur_blocks: list[_MdBlock] = [heading_block] if heading_block is not None else []
    cur_tokens = estimate_tokens(heading_block.text) if heading_block is not None else 0

    for block in body_blocks:
        b_tokens = estimate_tokens(block.text)
        has_body = any(b.kind != "heading" for b in cur_blocks)

        if has_body and (
            cur_tokens + b_tokens > cfg.parent_max_tokens
            or (
                cur_tokens >= cfg.parent_target_tokens
                and cur_tokens + b_tokens > cfg.parent_target_tokens
            )
        ):
            parents.append((raw_section.heading_path, raw_section.heading_anchor, cur_blocks))
            cur_blocks = [heading_block, block] if heading_block is not None else [block]
            cur_tokens = (
                estimate_tokens(heading_block.text) + b_tokens
                if heading_block is not None
                else b_tokens
            )
        else:
            cur_blocks.append(block)
            cur_tokens += b_tokens

    if cur_blocks:
        parents.append((raw_section.heading_path, raw_section.heading_anchor, cur_blocks))

    return parents


def _extract_overlap_tail(blocks: Sequence[_MdBlock], overlap_tokens: int) -> str:
    """Extract safe trailing prose overlap without carrying broken code fences or tables."""
    if overlap_tokens <= 0 or not blocks:
        return ""

    # Only carry overlap from prose blocks so we never duplicate broken fences/tables.
    last = blocks[-1]
    if last.kind != "prose":
        return ""

    words = last.text.split()
    if not words:
        return ""

    tail_words: list[str] = []
    for word in reversed(words):
        candidate = " ".join([word, *tail_words]) if tail_words else word
        if tail_words and estimate_tokens(candidate) > overlap_tokens:
            break
        tail_words.insert(0, word)

    return " ".join(tail_words)


def _chunk_markdown_parent_into_children(
    blocks: Sequence[_MdBlock],
    *,
    prefix: str,
    cfg: ChunkingConfig,
) -> list[str]:
    """Create child chunk texts prefixed with `prefix`, preserving code blocks and tables."""
    prefix_tokens = estimate_tokens(prefix)
    body_target = max(40, cfg.child_target_tokens - prefix_tokens)
    body_max = max(body_target, cfg.child_max_tokens - prefix_tokens)

    # Expand any individual block that cannot fit in a single child chunk.
    atomic: list[_MdBlock] = []
    for block in blocks:
        if block.kind == "heading" and len(blocks) > 1:
            # Heading path is already in the breadcrumb prefix; keep heading line with first block.
            atomic.append(block)
            continue
        atomic.extend(
            _expand_oversized_block(
                block,
                target_tokens=body_target,
                max_tokens=body_max,
            )
        )

    chunks: list[str] = []
    cur_blocks: list[_MdBlock] = []
    cur_tokens = 0
    overlap_prefix = ""

    def _emit_current() -> None:
        nonlocal overlap_prefix
        body_text = "\n\n".join(b.text for b in cur_blocks).strip()
        if overlap_prefix:
            full_body = f"{overlap_prefix}\n\n{body_text}" if body_text else overlap_prefix
        else:
            full_body = body_text
        if full_body:
            chunks.append(f"{prefix}{full_body}")
        overlap_prefix = _extract_overlap_tail(cur_blocks, cfg.child_overlap_tokens)

    for block in atomic:
        b_tokens = estimate_tokens(block.text)
        overlap_tokens = estimate_tokens(overlap_prefix) if overlap_prefix else 0
        has_content = any(b.kind != "heading" for b in cur_blocks)

        if has_content and (
            overlap_tokens + cur_tokens + b_tokens > body_max
            or (
                overlap_tokens + cur_tokens >= body_target
                and overlap_tokens + cur_tokens + b_tokens > body_target
            )
        ):
            _emit_current()
            cur_blocks = [block]
            cur_tokens = b_tokens
        else:
            cur_blocks.append(block)
            cur_tokens += b_tokens

    if cur_blocks:
        _emit_current()

    return chunks


def _split_code_into_parent_blocks(code: str, cfg: ChunkingConfig) -> list[tuple[str, int, int]]:
    """Keep small code files (3-5 KB) intact; split oversized files at top-level declarations.

    Returns tuples of `(code_text, start_line_1based, end_line_1based)`.
    """
    lines = code.split("\n")
    if estimate_tokens(code) <= cfg.parent_max_tokens:
        return [(code, 1, len(lines))]

    # Partition into logical groups starting at top-level definitions.
    groups: list[tuple[int, list[str]]] = []
    cur_start = 1
    cur_lines: list[str] = []

    for idx, line in enumerate(lines, start=1):
        is_top_level = bool(line) and not line[0].isspace() and bool(_CODE_BOUNDARY_RE.match(line))
        if is_top_level and cur_lines and any(ln.strip() for ln in cur_lines):
            groups.append((cur_start, cur_lines))
            cur_start = idx
            cur_lines = [line]
        else:
            cur_lines.append(line)

    if cur_lines:
        groups.append((cur_start, cur_lines))

    # Pack groups into Parent sections up to `parent_target_tokens` / `parent_max_tokens`.
    parents: list[tuple[str, int, int]] = []
    acc_start = 1
    acc_lines: list[str] = []
    acc_tokens = 0

    for g_start, g_lines in groups:
        g_text = "\n".join(g_lines)
        g_tokens = estimate_tokens(g_text)

        if g_tokens > cfg.parent_max_tokens:
            if acc_lines:
                parents.append(("\n".join(acc_lines), acc_start, acc_start + len(acc_lines) - 1))
                acc_lines = []
                acc_tokens = 0

            # Hard line-based split for a single huge function/class
            sub_start = g_start
            sub_lines: list[str] = []
            sub_tokens = 0
            for offset, ln in enumerate(g_lines):
                ln_tokens = estimate_tokens(ln)
                if sub_lines and sub_tokens + ln_tokens > cfg.parent_target_tokens:
                    parents.append(
                        ("\n".join(sub_lines), sub_start, sub_start + len(sub_lines) - 1)
                    )
                    sub_start = g_start + offset
                    sub_lines = [ln]
                    sub_tokens = ln_tokens
                else:
                    sub_lines.append(ln)
                    sub_tokens += ln_tokens
            if sub_lines:
                parents.append(("\n".join(sub_lines), sub_start, sub_start + len(sub_lines) - 1))
            continue

        if acc_lines and (
            acc_tokens + g_tokens > cfg.parent_max_tokens
            or (
                acc_tokens >= cfg.parent_target_tokens
                and acc_tokens + g_tokens > cfg.parent_target_tokens
            )
        ):
            parents.append(("\n".join(acc_lines), acc_start, acc_start + len(acc_lines) - 1))
            acc_start = g_start
            acc_lines = list(g_lines)
            acc_tokens = g_tokens
        else:
            if not acc_lines:
                acc_start = g_start
            acc_lines.extend(g_lines)
            acc_tokens += g_tokens

    if acc_lines:
        parents.append(("\n".join(acc_lines), acc_start, acc_start + len(acc_lines) - 1))

    return parents


def _chunk_code_parent_into_children(
    code_text: str,
    *,
    start_line: int,
    language: str | None,
    prefix: str,
    cfg: ChunkingConfig,
) -> list[str]:
    """Slice a code Parent section into overlapping line-bounded fenced child chunks."""
    lang = language or ""
    fence_overhead = estimate_tokens(f"{prefix}```{lang}\n\n```")
    body_target = max(40, cfg.child_target_tokens - fence_overhead)
    body_max = max(body_target, cfg.child_max_tokens - fence_overhead)

    lines = code_text.split("\n")
    if estimate_tokens(code_text) <= body_max:
        return [f"{prefix}```{lang}\n{code_text}\n```"]

    chunks: list[str] = []
    n = len(lines)
    idx = 0

    while idx < n:
        end = idx
        acc_tokens = 0
        while end < n:
            ln_tokens = estimate_tokens(lines[end])
            if end > idx and acc_tokens + ln_tokens > body_target:
                break
            acc_tokens += ln_tokens
            end += 1

        chunk_body = "\n".join(lines[idx:end])
        line_from = start_line + idx
        line_to = start_line + end - 1
        chunks.append(f"{prefix}Lines {line_from}-{line_to}:\n```{lang}\n{chunk_body}\n```")

        if end >= n:
            break

        # Compute line-level overlap without ever getting stuck
        overlap_lines = 0
        overlap_tok = 0
        back = end - 1
        while back > idx and overlap_tok < cfg.child_overlap_tokens:
            overlap_tok += estimate_tokens(lines[back])
            overlap_lines += 1
            back -= 1

        next_idx = end - overlap_lines
        idx = next_idx if next_idx > idx else end

    return chunks


def chunk_document(
    *,
    doc_id: str,
    doc_version: int,
    source_type: SourceType,
    doc_kind: DocKind,
    title: str,
    folder_path: str,
    source_url: str | None,
    source_modified_at: datetime | None,
    language: str | None,
    cleaned_content: str,
    chunking_config: ChunkingConfig,
    code_summary: str | None = None,
) -> ChunkingResult:
    """Split a cleaned document into Parent `SectionRecord`s and Child `ChunkPayload`s."""
    if not cleaned_content.strip():
        return ChunkingResult(sections=[], chunks=[])

    if doc_kind == DocKind.CODE:
        return _chunk_code_document(
            doc_id=doc_id,
            doc_version=doc_version,
            source_type=source_type,
            title=title,
            folder_path=folder_path,
            source_url=source_url,
            source_modified_at=source_modified_at,
            language=language,
            cleaned_content=cleaned_content,
            cfg=chunking_config,
            code_summary=code_summary,
        )

    return _chunk_markdown_document(
        doc_id=doc_id,
        doc_version=doc_version,
        source_type=source_type,
        title=title,
        folder_path=folder_path,
        source_url=source_url,
        source_modified_at=source_modified_at,
        cleaned_content=cleaned_content,
        cfg=chunking_config,
    )


def _chunk_markdown_document(
    *,
    doc_id: str,
    doc_version: int,
    source_type: SourceType,
    title: str,
    folder_path: str,
    source_url: str | None,
    source_modified_at: datetime | None,
    cleaned_content: str,
    cfg: ChunkingConfig,
) -> ChunkingResult:
    blocks = _parse_markdown_blocks(cleaned_content)
    if not blocks:
        return ChunkingResult(sections=[], chunks=[])

    raw_sections = _group_blocks_into_raw_sections(blocks)
    sections: list[SectionRecord] = []
    chunks: list[ChunkPayload] = []
    section_order = 0

    for raw_section in raw_sections:
        parent_slices = _split_section_to_parents(raw_section, cfg)
        for heading_path, heading_anchor, parent_blocks in parent_slices:
            content = "\n\n".join(b.text for b in parent_blocks).strip()
            if not content:
                continue

            section_id = make_section_id(doc_id, doc_version, section_order)
            section_url = build_section_url(
                source_url,
                heading_anchor,
                source_type=source_type,
            )
            sections.append(
                SectionRecord(
                    section_id=section_id,
                    doc_id=doc_id,
                    doc_version=doc_version,
                    section_order=section_order,
                    heading_path=list(heading_path),
                    heading_anchor=heading_anchor,
                    section_url=section_url,
                    content=content,
                    code_summary=None,
                    token_count=estimate_tokens(content),
                )
            )

            prefix = format_chunk_prefix(title, heading_path, source_modified_at)
            breadcrumb = format_chunk_breadcrumb(heading_path, title)
            child_texts = _chunk_markdown_parent_into_children(
                parent_blocks,
                prefix=prefix,
                cfg=cfg,
            )

            for chunk_index, chunk_text in enumerate(child_texts):
                chunks.append(
                    ChunkPayload(
                        doc_id=doc_id,
                        doc_version=doc_version,
                        section_id=section_id,
                        source_type=source_type,
                        doc_kind=DocKind.MARKDOWN,
                        title=title,
                        folder_path=folder_path,
                        heading_path=list(heading_path),
                        breadcrumb=breadcrumb,
                        source_url=source_url,
                        section_url=section_url,
                        chunk_index=chunk_index,
                        chunk_text=chunk_text,
                        is_code_summary=False,
                        language=None,
                    )
                )

            section_order += 1

    return ChunkingResult(sections=sections, chunks=chunks)


def _chunk_code_document(
    *,
    doc_id: str,
    doc_version: int,
    source_type: SourceType,
    title: str,
    folder_path: str,
    source_url: str | None,
    source_modified_at: datetime | None,
    language: str | None,
    cleaned_content: str,
    cfg: ChunkingConfig,
    code_summary: str | None,
) -> ChunkingResult:
    parent_slices = _split_code_into_parent_blocks(cleaned_content, cfg)
    sections: list[SectionRecord] = []
    chunks: list[ChunkPayload] = []

    base_heading = [folder_path, title] if folder_path else [title]
    cleaned_summary = code_summary.strip() if code_summary and code_summary.strip() else None

    for section_order, (code_slice, start_line, end_line) in enumerate(parent_slices):
        section_id = make_section_id(doc_id, doc_version, section_order)
        if len(parent_slices) == 1:
            heading_path = list(base_heading)
            heading_anchor = None
            section_url = source_url
        else:
            heading_path = [*base_heading, f"lines {start_line}-{end_line}"]
            heading_anchor = f"L{start_line}-L{end_line}"
            section_url = build_section_url(
                source_url,
                heading_anchor,
                source_type=source_type,
            )

        section_summary = cleaned_summary if section_order == 0 else None
        sections.append(
            SectionRecord(
                section_id=section_id,
                doc_id=doc_id,
                doc_version=doc_version,
                section_order=section_order,
                heading_path=heading_path,
                heading_anchor=heading_anchor,
                section_url=section_url,
                content=code_slice,
                code_summary=section_summary,
                token_count=estimate_tokens(code_slice),
            )
        )

        prefix = format_chunk_prefix(title, heading_path, source_modified_at)
        breadcrumb = format_chunk_breadcrumb(heading_path, title)
        next_chunk_index = 0

        if section_summary is not None:
            chunks.append(
                ChunkPayload(
                    doc_id=doc_id,
                    doc_version=doc_version,
                    section_id=section_id,
                    source_type=source_type,
                    doc_kind=DocKind.CODE,
                    title=title,
                    folder_path=folder_path,
                    heading_path=heading_path,
                    breadcrumb=breadcrumb,
                    source_url=source_url,
                    section_url=section_url,
                    chunk_index=0,
                    chunk_text=f"{prefix}Краткое описание файла:\n{section_summary}",
                    is_code_summary=True,
                    language=language,
                )
            )
            next_chunk_index = 1

        code_child_texts = _chunk_code_parent_into_children(
            code_slice,
            start_line=start_line,
            language=language,
            prefix=prefix,
            cfg=cfg,
        )
        for offset, chunk_text in enumerate(code_child_texts):
            chunks.append(
                ChunkPayload(
                    doc_id=doc_id,
                    doc_version=doc_version,
                    section_id=section_id,
                    source_type=source_type,
                    doc_kind=DocKind.CODE,
                    title=title,
                    folder_path=folder_path,
                    heading_path=heading_path,
                    breadcrumb=breadcrumb,
                    source_url=source_url,
                    section_url=section_url,
                    chunk_index=next_chunk_index + offset,
                    chunk_text=chunk_text,
                    is_code_summary=False,
                    language=language,
                )
            )

    return ChunkingResult(sections=sections, chunks=chunks)
