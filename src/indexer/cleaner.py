"""Markdown & code preprocessing: strips Google Docs base64 images and normalizes whitespace."""

from __future__ import annotations

import re

from shared.contracts import DocKind

IMAGE_OMITTED_PLACEHOLDER = "[image omitted]"

_FENCE_LINE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")

# Reference-style base64 definition emitted by Google Docs Markdown export:
#   [image1]: <data:image/png;base64,iVBORw0KGgo...>
#   [image1]: data:image/png;base64,iVBORw0KGgo... "optional title"
_REF_DEF_BASE64_START_RE = re.compile(
    r"^[ \t]{0,3}\[([^\]]+)\]:[ \t]*<?data:image/[^;\s>]+;base64,[A-Za-z0-9+/=_-]*>?"
    r"(?:[ \t]+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?[ \t]*$",
    flags=re.IGNORECASE,
)
_BASE64_CONTINUATION_RE = re.compile(r"^[ \t]+[A-Za-z0-9+/=_-]{16,}>?[ \t]*$")

# Inline Markdown image with data:image/...;base64,... payload (possibly multiline or angle-bracketed)
_INLINE_BASE64_IMAGE_RE = re.compile(
    r"!\[[^\]]*\]\(\s*<?data:image/[^;\s>)]+;base64,"
    r"[A-Za-z0-9+/=_-]+(?:\s+[A-Za-z0-9+/=_-]+)*>?"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)",
    flags=re.IGNORECASE,
)

# HTML <img ... src="data:image/...;base64,..." ...>
_HTML_BASE64_IMG_RE = re.compile(
    r"<img\b[^>]*?\bsrc\s*=\s*(['\"])data:image/[^;\"']+;base64,"
    r"[A-Za-z0-9+/=_-]+(?:\s+[A-Za-z0-9+/=_-]+)*\1[^>]*>",
    flags=re.IGNORECASE,
)

# Stray raw data:image URI outside code fences
_BARE_BASE64_DATA_URI_RE = re.compile(
    r"<?data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]{16,}>?",
    flags=re.IGNORECASE,
)

# Reference-style image usages: ![alt][ref], ![ref][], or shortcut ![ref]
_REF_IMAGE_FULL_RE = re.compile(r"!\[([^\]]*)\]\[([^\]]*)\]")
_REF_IMAGE_SHORTCUT_RE = re.compile(r"!\[([^\]]+)\](?![(\[])")


def _split_fenced_segments(text: str) -> list[tuple[bool, str]]:
    """Split text into alternating `(is_fenced_code, segment_text)` chunks."""
    lines = text.split("\n")
    segments: list[tuple[bool, str]] = []
    buffer: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines:
        match = _FENCE_LINE_RE.match(line)
        if not in_fence:
            if match:
                if buffer:
                    segments.append((False, "\n".join(buffer)))
                    buffer = []
                marker = match.group(1)
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                buffer.append(line)
            else:
                buffer.append(line)
        else:
            buffer.append(line)
            if (
                match
                and match.group(1)[0] == fence_char
                and len(match.group(1)) >= fence_len
                and line.strip() == match.group(1)
            ):
                segments.append((True, "\n".join(buffer)))
                buffer = []
                in_fence = False

    if buffer:
        segments.append((in_fence, "\n".join(buffer)))

    return segments


def _strip_reference_base64_defs(segment: str) -> tuple[str, set[str]]:
    """Remove `[id]: <data:image/...;base64,...>` definitions and collect their lowercased IDs."""
    removed_ids: set[str] = set()
    kept_lines: list[str] = []
    skipping_continuation = False

    for line in segment.split("\n"):
        if skipping_continuation:
            if _BASE64_CONTINUATION_RE.match(line):
                continue
            skipping_continuation = False

        match = _REF_DEF_BASE64_START_RE.match(line)
        if match:
            ref_id = match.group(1).strip().lower()
            if ref_id:
                removed_ids.add(ref_id)
            skipping_continuation = True
            continue

        kept_lines.append(line)

    return "\n".join(kept_lines), removed_ids


def _replace_removed_ref_images(segment: str, removed_ids: set[str]) -> str:
    """Replace reference-style image usages pointing to removed base64 definitions."""
    if not removed_ids:
        return segment

    def _replace_full(match: re.Match[str]) -> str:
        alt = match.group(1).strip()
        ref = match.group(2).strip()
        key = (ref or alt).lower()
        if key in removed_ids:
            return IMAGE_OMITTED_PLACEHOLDER
        return match.group(0)

    def _replace_shortcut(match: re.Match[str]) -> str:
        key = match.group(1).strip().lower()
        if key in removed_ids:
            return IMAGE_OMITTED_PLACEHOLDER
        return match.group(0)

    result = _REF_IMAGE_FULL_RE.sub(_replace_full, segment)
    result = _REF_IMAGE_SHORTCUT_RE.sub(_replace_shortcut, result)
    return result


def _normalize_prose_whitespace(segment: str) -> str:
    """Trim trailing whitespace and collapse excessive blank lines in non-code Markdown."""
    lines = [line.rstrip(" \t") for line in segment.split("\n")]
    normalized = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", normalized)


def clean_markdown(text: str, *, strip_base64_images: bool = True) -> str:
    """Clean Markdown exported from Google Docs or local files without damaging code blocks.

    - Normalizes line endings (`CRLF`/`CR` -> `LF`).
    - Strips inline `![alt](data:image/...;base64,...)` AND reference-style
      `[id]: <data:image/...;base64,...>` blobs outside fenced code blocks,
      replacing image references cleanly with `[image omitted]`.
    - Collapses 3+ consecutive blank lines outside fenced code blocks.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    segments = _split_fenced_segments(normalized)

    all_removed_ids: set[str] = set()
    intermediate: list[tuple[bool, str]] = []

    for is_fenced, seg in segments:
        if is_fenced:
            intermediate.append((True, seg))
            continue

        cleaned_seg = seg
        if strip_base64_images:
            cleaned_seg, removed = _strip_reference_base64_defs(cleaned_seg)
            all_removed_ids.update(removed)
            cleaned_seg = _INLINE_BASE64_IMAGE_RE.sub(IMAGE_OMITTED_PLACEHOLDER, cleaned_seg)
            cleaned_seg = _HTML_BASE64_IMG_RE.sub(IMAGE_OMITTED_PLACEHOLDER, cleaned_seg)
        intermediate.append((False, cleaned_seg))

    rebuilt_parts: list[str] = []
    for is_fenced, seg in intermediate:
        if is_fenced:
            rebuilt_parts.append(seg)
            continue

        processed = seg
        if strip_base64_images:
            processed = _replace_removed_ref_images(processed, all_removed_ids)
            processed = _BARE_BASE64_DATA_URI_RE.sub(IMAGE_OMITTED_PLACEHOLDER, processed)
        processed = _normalize_prose_whitespace(processed)
        rebuilt_parts.append(processed)

    joined = "\n".join(rebuilt_parts)
    # Normalize blank lines at fence boundaries without touching content inside fences.
    final_segments = _split_fenced_segments(joined)
    output_parts: list[str] = []
    last_idx = len(final_segments) - 1
    for idx, (is_fenced, seg) in enumerate(final_segments):
        if is_fenced:
            output_parts.append(seg)
            continue

        part = re.sub(r"\n{3,}", "\n\n", seg)
        if not part.strip("\n"):
            if 0 < idx < last_idx:
                # Collapse any number of blank lines between two fences to a single blank line.
                output_parts.append("")
            continue

        if idx == 0:
            part = part.lstrip("\n")
        elif part.startswith("\n\n"):
            # `"\n".join` adds 1 newline after the preceding fence, so keep at most 1 leading LF.
            part = "\n" + part.lstrip("\n")

        if idx == last_idx:
            part = part.rstrip("\n")
        elif part.endswith("\n\n"):
            # `"\n".join` adds 1 newline before the next fence, so keep at most 1 trailing LF.
            part = part.rstrip("\n") + "\n"

        output_parts.append(part)

    return "\n".join(output_parts).strip()


def clean_document(
    raw_content: str,
    *,
    doc_kind: DocKind,
    strip_base64_images: bool = True,
) -> str:
    """Preprocess raw document content according to its `DocKind`."""
    if doc_kind == DocKind.CODE:
        return raw_content.replace("\r\n", "\n").replace("\r", "\n")
    return clean_markdown(raw_content, strip_base64_images=strip_base64_images)
