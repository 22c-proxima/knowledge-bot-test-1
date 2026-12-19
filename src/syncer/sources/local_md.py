"""Local filesystem Markdown and source-code KnowledgeSource implementation."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import os
import re
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from shared.config import DEFAULT_CODE_EXTENSIONS
from shared.contracts import (
    DocKind,
    LocalMarkdownSourceConfig,
    NormalizedDocument,
    SourceType,
)
from shared.logging import get_logger

logger = get_logger(__name__)

MARKDOWN_EXTENSIONS: frozenset[str] = frozenset({".md", ".markdown"})

DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".idea",
    ".vscode",
    "dist",
    "build",
    ".DS_Store",
    "Thumbs.db",
    "*.pyc",
    "*.pyo",
    "*.so",
    "*.dll",
    "*.exe",
    "*.min.js",
    "*.min.css",
    "*.lock",
)

EXTENSION_LANGUAGE_MAP: dict[str, tuple[str, str]] = {
    ".py": ("python", "text/x-python"),
    ".pyi": ("python", "text/x-python"),
    ".ts": ("typescript", "text/typescript"),
    ".tsx": ("tsx", "text/tsx"),
    ".js": ("javascript", "text/javascript"),
    ".mjs": ("javascript", "text/javascript"),
    ".cjs": ("javascript", "text/javascript"),
    ".jsx": ("jsx", "text/jsx"),
    ".go": ("go", "text/x-go"),
    ".rs": ("rust", "text/x-rust"),
    ".sql": ("sql", "application/sql"),
    ".sh": ("bash", "text/x-shellscript"),
    ".bash": ("bash", "text/x-shellscript"),
    ".zsh": ("zsh", "text/x-shellscript"),
    ".yaml": ("yaml", "application/yaml"),
    ".yml": ("yaml", "application/yaml"),
    ".json": ("json", "application/json"),
    ".toml": ("toml", "application/toml"),
    ".xml": ("xml", "application/xml"),
    ".ini": ("ini", "text/plain"),
    ".cfg": ("ini", "text/plain"),
    ".dockerfile": ("dockerfile", "text/x-dockerfile"),
    ".c": ("c", "text/x-c"),
    ".h": ("c", "text/x-c"),
    ".cpp": ("cpp", "text/x-c++"),
    ".cc": ("cpp", "text/x-c++"),
    ".hpp": ("cpp", "text/x-c++"),
    ".java": ("java", "text/x-java"),
    ".kt": ("kotlin", "text/x-kotlin"),
    ".cs": ("csharp", "text/x-csharp"),
    ".rb": ("ruby", "text/x-ruby"),
    ".php": ("php", "text/x-php"),
    ".swift": ("swift", "text/x-swift"),
    ".scala": ("scala", "text/x-scala"),
    ".lua": ("lua", "text/x-lua"),
    ".tf": ("hcl", "text/plain"),
    ".hcl": ("hcl", "text/plain"),
    ".proto": ("protobuf", "text/plain"),
    ".graphql": ("graphql", "text/plain"),
    ".html": ("html", "text/html"),
    ".css": ("css", "text/css"),
    ".scss": ("scss", "text/x-scss"),
    ".makefile": ("makefile", "text/x-makefile"),
}

_FRONTMATTER_RE = re.compile(r"\A---\n.*?\n---\n", flags=re.DOTALL)
_H1_RE = re.compile(r"^[ \t]{0,3}#[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", flags=re.MULTILINE)
_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


def normalize_text(content: str) -> str:
    """Normalize line endings to LF for deterministic hashing."""
    return content.replace("\r\n", "\n").replace("\r", "\n")


def compute_content_hash(normalized_content: str) -> str:
    """Compute SHA-256 hex digest of normalized UTF-8 content."""
    return hashlib.sha256(normalized_content.encode("utf-8")).hexdigest()


def detect_file_classification(
    filename: str,
    code_extensions: frozenset[str],
) -> tuple[DocKind, str | None, str] | None:
    """Classify a filename into `(doc_kind, language, mime_type)` or `None` if unsupported."""
    lower_name = filename.lower()
    suffix = Path(lower_name).suffix

    if suffix in MARKDOWN_EXTENSIONS:
        return (DocKind.MARKDOWN, None, "text/markdown")

    if lower_name == "dockerfile" and ".dockerfile" in code_extensions:
        return (DocKind.CODE, "dockerfile", "text/x-dockerfile")

    if lower_name == "makefile" and ".makefile" in code_extensions:
        return (DocKind.CODE, "makefile", "text/x-makefile")

    if suffix and suffix in code_extensions:
        lang, mime = EXTENSION_LANGUAGE_MAP.get(suffix, (suffix.lstrip("."), "text/plain"))
        return (DocKind.CODE, lang, mime)

    return None


def extract_markdown_title(normalized_content: str, fallback_title: str) -> str:
    """Extract the first top-level H1 heading outside YAML frontmatter and fenced code blocks."""
    body = _FRONTMATTER_RE.sub("", normalized_content, count=1)
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in body.split("\n"):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue

        if in_fence:
            continue

        h1_match = _H1_RE.match(line)
        if h1_match:
            candidate = h1_match.group(1).strip()
            # Strip trailing attribute syntax like `{#heading-id}` if present.
            candidate = re.sub(r"\s*\{#[^}]+\}\s*$", "", candidate).strip()
            if candidate:
                return candidate

    return fallback_title


def _decode_text_bytes(raw_bytes: bytes) -> str | None:
    """Decode UTF-8 text (handling optional BOM), rejecting binary payloads."""
    if b"\x00" in raw_bytes:
        return None
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None


def _matches_any_pattern(name: str, rel_posix: str, patterns: Sequence[str]) -> bool:
    return any(
        fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel_posix, pattern)
        for pattern in patterns
    )


class LocalMarkdownSource:
    """KnowledgeSource reading local Markdown and source-code files."""

    def __init__(
        self,
        config: LocalMarkdownSourceConfig,
        *,
        code_extensions: Sequence[str] = DEFAULT_CODE_EXTENSIONS,
        max_code_bytes: int = 65_536,
        max_markdown_bytes: int | None = None,
        ignore_patterns: Sequence[str] | None = None,
    ) -> None:
        self._config = config
        self._root_dir = Path(config.root_dir)
        self._base_url = config.base_url.rstrip("/") if config.base_url else None
        self._code_extensions: frozenset[str] = frozenset(
            ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in code_extensions
        )
        self._max_code_bytes = max_code_bytes
        self._max_markdown_bytes = (
            max_markdown_bytes if max_markdown_bytes is not None else config.max_markdown_bytes
        )
        resolved_ignores: Sequence[str]
        if ignore_patterns is not None:
            resolved_ignores = ignore_patterns
        elif config.ignore_patterns is not None:
            resolved_ignores = config.ignore_patterns
        else:
            resolved_ignores = DEFAULT_IGNORE_PATTERNS
        self._ignore_patterns = tuple(resolved_ignores)

    @property
    def kb_id(self) -> str:
        return self._config.kb_id

    @property
    def source_id(self) -> str:
        return self._config.source_id

    @property
    def source_type(self) -> SourceType:
        return SourceType.LOCAL_MD

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    async def healthcheck(self) -> bool:
        """Verify that the configured root directory exists and is readable."""
        return await asyncio.to_thread(self._check_root_dir)

    def _check_root_dir(self) -> bool:
        try:
            return self._root_dir.is_dir() and os.access(self._root_dir, os.R_OK)
        except OSError:
            return False

    async def list_documents(self) -> AsyncIterator[NormalizedDocument]:
        """Walk the configured directory and yield normalized Markdown & code documents."""
        docs = await asyncio.to_thread(self._scan_directory)
        for doc in docs:
            yield doc

    def _scan_directory(self) -> list[NormalizedDocument]:
        if not self._root_dir.is_dir():
            raise FileNotFoundError(f"LocalMarkdownSource root_dir not found: {self._root_dir}")

        root_resolved = self._root_dir.resolve()
        documents: list[NormalizedDocument] = []

        for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
            current_dir = Path(dirpath)
            rel_dir = current_dir.relative_to(root_resolved)

            # Prune ignored directories in-place and sort for deterministic traversal.
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                rel_sub = (rel_dir / dname).as_posix() if rel_dir != Path(".") else dname
                if _matches_any_pattern(dname, rel_sub, self._ignore_patterns):
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                rel_path = (rel_dir / fname) if rel_dir != Path(".") else Path(fname)
                rel_posix = PurePosixPath(rel_path.as_posix()).as_posix()

                if _matches_any_pattern(fname, rel_posix, self._ignore_patterns):
                    continue

                classification = detect_file_classification(fname, self._code_extensions)
                if classification is None:
                    continue

                doc_kind, language, mime_type = classification
                full_path = current_dir / fname

                try:
                    resolved_file = full_path.resolve()
                    if not resolved_file.is_relative_to(root_resolved):
                        logger.warning(
                            "Skipping symlink escaping root_dir",
                            extra={"rel_path": rel_posix},
                        )
                        continue
                    stat = resolved_file.stat()
                except OSError as exc:
                    logger.warning(
                        "Failed to stat local file; skipping",
                        extra={"rel_path": rel_posix, "error": str(exc)},
                    )
                    continue

                size_limit = (
                    self._max_code_bytes if doc_kind == DocKind.CODE else self._max_markdown_bytes
                )
                if stat.st_size > size_limit:
                    logger.warning(
                        "Skipping file exceeding configured size limit",
                        extra={
                            "rel_path": rel_posix,
                            "doc_kind": doc_kind.value,
                            "size_bytes": stat.st_size,
                            "limit_bytes": size_limit,
                        },
                    )
                    continue

                try:
                    raw_bytes = resolved_file.read_bytes()
                except OSError as exc:
                    logger.warning(
                        "Failed to read local file; skipping",
                        extra={"rel_path": rel_posix, "error": str(exc)},
                    )
                    continue

                decoded = _decode_text_bytes(raw_bytes)
                if decoded is None:
                    logger.warning(
                        "Skipping binary or non-UTF-8 local file",
                        extra={"rel_path": rel_posix},
                    )
                    continue

                normalized = normalize_text(decoded)
                content_hash = compute_content_hash(normalized)

                parent_posix = PurePosixPath(rel_posix).parent.as_posix()
                folder_path = "" if parent_posix == "." else parent_posix

                title = (
                    extract_markdown_title(normalized, Path(fname).stem)
                    if doc_kind == DocKind.MARKDOWN
                    else fname
                )

                source_url = (
                    f"{self._base_url}/{quote(rel_posix, safe='/')}"
                    if self._base_url is not None
                    else None
                )
                modified_at = datetime.fromtimestamp(stat.st_mtime, tz=UTC)

                documents.append(
                    NormalizedDocument(
                        kb_id=self.kb_id,
                        source_id=self.source_id,
                        source_type=SourceType.LOCAL_MD,
                        external_id=rel_posix,
                        title=title,
                        raw_content=normalized,
                        content_hash=content_hash,
                        doc_kind=doc_kind,
                        mime_type=mime_type,
                        language=language,
                        folder_path=folder_path,
                        source_url=source_url,
                        source_modified_at=modified_at,
                        metadata={
                            "file_name": fname,
                            "rel_path": rel_posix,
                            "size_bytes": stat.st_size,
                        },
                    )
                )

        return documents
