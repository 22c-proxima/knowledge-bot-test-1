"""Safe Markdown-to-Telegram-HTML conversion, source attribution, and tag-safe splitting."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence

from tg_bot.rag import Citation

TELEGRAM_HARD_MAX_CHARS = 4096

_FENCED_CODE_RE = re.compile(
    r"```([A-Za-z0-9_+\-.#]*)[ \t]*\r?\n([\s\S]*?)```",
)
_INLINE_CODE_RE = re.compile(r"`([^`\r\n]+)`")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]\r\n]+)\]\((https?://[^\s)]+)\)")
_SAFE_LANG_RE = re.compile(r"^[A-Za-z0-9_+\-]+$")

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*$", flags=re.MULTILINE)
_BULLET_RE = re.compile(r"^[ \t]*[-*][ \t]+", flags=re.MULTILINE)
_BOLD_STAR_RE = re.compile(r"\*\*([^\n*](?:[^\n]*?[^\n*])?)\*\*")
_BOLD_UNDER_RE = re.compile(r"(?<!\w)__([^\n_](?:[^\n]*?[^\n_])?)__(?!\w)")
_STRIKE_RE = re.compile(r"~~([^\n~](?:[^\n]*?[^\n~])?)~~")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^\n*](?:[^\n*]*?[^\n*])?)\*(?!\*)")
_ITALIC_UNDER_RE = re.compile(r"(?<![\w/])_([^\n_](?:[^\n_]*?[^\n_])?)_(?![\w/])")

_HTML_TOKEN_RE = re.compile(
    r"(?P<close></(?P<close_name>[a-zA-Z][a-zA-Z0-9-]*)>)"
    r"|(?P<open><(?P<open_name>[a-zA-Z][a-zA-Z0-9-]*)(?:\s[^<>]*)?>)"
    r"|(?P<entity>&[a-zA-Z0-9#]+;)"
    r"|(?P<text>[^<&]+)"
    r"|(?P<char>.)"
)


def is_safe_http_url(url: str | None) -> bool:
    """Return True only for http(s) URLs safe to place in `<a href>`."""
    if not url:
        return False
    stripped = url.strip()
    return stripped.startswith(("http://", "https://")) and " " not in stripped


def escape_html(text: str) -> str:
    """Escape untrusted text for Telegram HTML parse mode."""
    return html.escape(text, quote=True)


def markdown_to_telegram_html(markdown_text: str) -> str:
    """Convert standard Markdown to safe Telegram HTML (`<b>`, `<i>`, `<code>`, `<pre>`, `<a>`).

    Escapes `&`, `<`, `>` everywhere outside generated tags so raw document or LLM output
    can never trigger Telegram HTML parse errors.
    """
    if not markdown_text:
        return ""

    text = markdown_text.replace("\r\n", "\n").replace("\r", "\n")

    fenced_blocks: list[str] = []
    inline_codes: list[str] = []
    links: list[str] = []

    def _replace_fenced(match: re.Match[str]) -> str:
        lang = match.group(1).strip()
        code = match.group(2).rstrip("\n")
        escaped_code = escape_html(code)
        if lang and _SAFE_LANG_RE.match(lang):
            rendered = f'<pre><code class="language-{lang}">{escaped_code}</code></pre>'
        else:
            rendered = f"<pre>{escaped_code}</pre>"
        token = f"\x00FENCE{len(fenced_blocks)}\x00"
        fenced_blocks.append(rendered)
        return token

    def _replace_inline_code(match: re.Match[str]) -> str:
        rendered = f"<code>{escape_html(match.group(1))}</code>"
        token = f"\x00CODE{len(inline_codes)}\x00"
        inline_codes.append(rendered)
        return token

    def _replace_link(match: re.Match[str]) -> str:
        label = match.group(1).strip()
        url = match.group(2).strip()
        if not is_safe_http_url(url):
            return match.group(0)
        rendered = f'<a href="{escape_html(url)}">{escape_html(label)}</a>'
        token = f"\x00LINK{len(links)}\x00"
        links.append(rendered)
        return token

    # 1. Extract code and links before escaping so code/URLs are never mangled by inline regexes.
    text = _FENCED_CODE_RE.sub(_replace_fenced, text)
    text = _INLINE_CODE_RE.sub(_replace_inline_code, text)
    text = _MARKDOWN_LINK_RE.sub(_replace_link, text)

    # 2. Escape all remaining untrusted characters.
    text = escape_html(text)

    # 3. Apply safe Markdown formatting on escaped text.
    text = _HEADING_RE.sub(r"<b>\2</b>", text)
    text = _BULLET_RE.sub("• ", text)
    text = _BOLD_STAR_RE.sub(r"<b>\1</b>", text)
    text = _BOLD_UNDER_RE.sub(r"<b>\1</b>", text)
    text = _STRIKE_RE.sub(r"<s>\1</s>", text)
    text = _ITALIC_STAR_RE.sub(r"<i>\1</i>", text)
    text = _ITALIC_UNDER_RE.sub(r"<i>\1</i>", text)

    # 4. Restore placeholders in reverse extraction order.
    for idx, rendered in enumerate(links):
        text = text.replace(f"\x00LINK{idx}\x00", rendered)
    for idx, rendered in enumerate(inline_codes):
        text = text.replace(f"\x00CODE{idx}\x00", rendered)
    for idx, rendered in enumerate(fenced_blocks):
        text = text.replace(f"\x00FENCE{idx}\x00", rendered)

    return text.strip()


def format_sources_block(citations: Sequence[Citation]) -> str:
    """Render a compact HTML source attribution block (`Документ → Раздел`)."""
    if not citations:
        return ""

    seen: set[tuple[str, tuple[str, ...], str | None]] = set()
    lines: list[str] = ["<b>Источники:</b>"]

    changes = {citation.attribution.changes for citation in citations if citation.attribution}
    common_changes = next(iter(changes)) if len(changes) == 1 else None
    attributed: set[str] = set()
    for citation in citations:
        url = citation.url if is_safe_http_url(citation.url) else None
        heading_tuple = tuple(h.strip() for h in citation.heading_path if h.strip())
        dedup_key = (citation.title.strip(), heading_tuple, url)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        title_text = citation.title.strip() or citation.doc_id
        safe_title = escape_html(title_text)
        if url is not None:
            doc_part = f'<a href="{escape_html(url)}">{safe_title}</a>'
        else:
            doc_part = safe_title

        if heading_tuple and heading_tuple != (title_text,):
            safe_path = escape_html(" › ".join(heading_tuple))
            lines.append(f"• {doc_part} → {safe_path}")
        else:
            lines.append(f"• {doc_part}")

        attr = citation.attribution
        if attr is not None and citation.doc_id not in attributed:
            attributed.add(citation.doc_id)
            label = escape_html(attr.license_name)
            if is_safe_http_url(attr.license_url):
                label = f'<a href="{escape_html(attr.license_url)}">{label}</a>'
            parts = [label]
            if is_safe_http_url(attr.attribution_url):
                parts.append(f'<a href="{escape_html(attr.attribution_url)}">авторы и история</a>')
            if citation.url != attr.revision_url and is_safe_http_url(attr.revision_url):
                parts.append(f'<a href="{escape_html(attr.revision_url)}">версия</a>')
            if attr.changes and not common_changes:
                parts.append(escape_html(attr.changes))
            lines.append("  ↳ " + " · ".join(parts))

    if common_changes and attributed:
        lines.append("Примечание к лицензированным источникам: " + escape_html(common_changes))
    return "\n".join(lines) if len(lines) > 1 else ""


def _closing_suffix(open_stack: Sequence[tuple[str, str]]) -> str:
    return "".join(f"</{name}>" for name, _ in reversed(open_stack))


def _choose_text_split_index(text: str, limit: int, *, allow_hard_break: bool) -> int:
    if len(text) <= limit:
        return len(text)
    if limit <= 0:
        return 0

    window = text[:limit]
    para_idx = window.rfind("\n\n")
    if para_idx > 0:
        return para_idx + 2

    newline_idx = window.rfind("\n")
    if newline_idx > 0:
        return newline_idx + 1

    space_idx = window.rfind(" ")
    if space_idx > 0:
        return space_idx + 1

    return limit if allow_hard_break else 0


def split_telegram_html(
    html_text: str,
    *,
    max_len: int = TELEGRAM_HARD_MAX_CHARS,
) -> list[str]:
    """Split HTML text into Telegram-safe chunks (`<= max_len`) with balanced tags.

    Never splits inside an HTML tag or entity and cleanly closes/re-opens active tags
    across chunk boundaries.
    """
    effective_max = max(64, min(max_len, TELEGRAM_HARD_MAX_CHARS))
    stripped = html_text.strip()
    if not stripped:
        return []
    if len(stripped) <= effective_max:
        return [stripped]

    chunks: list[str] = []
    open_stack: list[tuple[str, str]] = []
    current_parts: list[str] = []
    current_len = 0
    has_payload = False

    def _flush() -> None:
        nonlocal current_parts, current_len, has_payload
        if not current_parts:
            return
        chunk = "".join(current_parts) + _closing_suffix(open_stack)
        if chunk.strip():
            chunks.append(chunk)
        reopened = [open_tag for _, open_tag in open_stack]
        current_parts = reopened
        current_len = sum(len(part) for part in reopened)
        has_payload = False

    for match in _HTML_TOKEN_RE.finditer(stripped):
        close_tag = match.group("close")
        open_tag = match.group("open")
        entity = match.group("entity")
        text_span = match.group("text") or match.group("char")

        if open_tag is not None:
            open_name = match.group("open_name")
            assert open_name is not None
            tag_name = open_name.lower()
            next_stack = [*open_stack, (tag_name, open_tag)]
            needed = len(open_tag) + len(_closing_suffix(next_stack))
            if has_payload and current_len + needed > effective_max:
                _flush()
            open_stack.append((tag_name, open_tag))
            current_parts.append(open_tag)
            current_len += len(open_tag)
            continue

        if close_tag is not None:
            close_name = match.group("close_name")
            assert close_name is not None
            tag_name = close_name.lower()
            # Pop matching tag from stack (closest match first).
            popped = False
            for rev_idx in range(len(open_stack) - 1, -1, -1):
                if open_stack[rev_idx][0] == tag_name:
                    del open_stack[rev_idx]
                    popped = True
                    break
            if popped:
                if (
                    not has_payload
                    and current_parts
                    and current_parts[-1].startswith(f"<{tag_name}")
                ):
                    removed = current_parts.pop()
                    current_len -= len(removed)
                else:
                    current_parts.append(close_tag)
                    current_len += len(close_tag)
            continue

        if entity is not None:
            close_len = len(_closing_suffix(open_stack))
            if has_payload and current_len + len(entity) + close_len > effective_max:
                _flush()
            current_parts.append(entity)
            current_len += len(entity)
            has_payload = True
            continue

        if text_span is not None:
            remaining = text_span
            while remaining:
                close_len = len(_closing_suffix(open_stack))
                available = effective_max - current_len - close_len

                if available <= 0:
                    if has_payload:
                        _flush()
                        continue
                    # Degenerate guard: open tags alone filled the chunk; emit safely.
                    chunks.append(remaining[:effective_max])
                    remaining = remaining[effective_max:]
                    continue

                if len(remaining) <= available:
                    current_parts.append(remaining)
                    current_len += len(remaining)
                    if remaining.strip():
                        has_payload = True
                    break

                split_at = _choose_text_split_index(
                    remaining,
                    available,
                    allow_hard_break=not has_payload,
                )
                if split_at == 0:
                    _flush()
                    continue

                piece = remaining[:split_at]
                current_parts.append(piece)
                current_len += len(piece)
                if piece.strip():
                    has_payload = True
                remaining = remaining[split_at:]
                _flush()

    if has_payload:
        final_chunk = "".join(current_parts) + _closing_suffix(open_stack)
        if final_chunk.strip():
            chunks.append(final_chunk)

    return chunks


def format_rag_answer(
    answer_markdown: str,
    citations: Sequence[Citation],
    *,
    max_chars: int = 3500,
) -> list[str]:
    """Convert a RAG Markdown answer + citations into Telegram-ready HTML chunks."""
    body_html = markdown_to_telegram_html(answer_markdown)
    sources_html = format_sources_block(citations)

    if body_html and sources_html:
        combined = f"{body_html}\n\n{sources_html}"
    else:
        combined = body_html or sources_html

    effective_limit = min(max_chars, TELEGRAM_HARD_MAX_CHARS)
    return split_telegram_html(combined, max_len=effective_limit)
