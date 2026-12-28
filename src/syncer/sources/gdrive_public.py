"""Anonymous, bounded ingestion of publicly shared Drive folders.

No cookies, API keys, OAuth, credentials loader or browser automation. Folder HTML
is an unofficial, bounded listing, NOT an authoritative inventory: automatic
removal reconciliation is deliberately disabled. Never evaluate page JavaScript.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from bs4 import BeautifulSoup

from shared.contracts import GDriveAuthMode, GDriveSourceConfig, NormalizedDocument
from shared.logging import get_logger
from syncer.sources.gdrive import (
    GDRIVE_FOLDER_MIME,
    GoogleDriveSource,
    _convert_html_to_markdown,
)

logger = get_logger(__name__)
_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_BOOTSTRAP = re.compile(r"_DRIVE_ivd['\"]\]\s*=\s*('(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")")
_ESCAPES = re.compile(r"\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)", re.DOTALL)
# Google's public folder HTML normally contains at most 50 items. At the boundary
# completeness is ambiguous, so require API auth instead of guessing pagination.
_PUBLIC_PAGE_BOUNDARY = 50


class PublicDriveError(RuntimeError):
    """Public access, response schema or bounded traversal could not be verified."""


@dataclass(frozen=True)
class PublicResponse:
    body: bytes
    content_type: str
    content_disposition: str = ""


def validate_public_url(url: str) -> None:
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError as exc:
        raise PublicDriveError("Invalid public Drive request URL") from exc
    if (
        parsed.scheme != "https"
        or parsed.username
        or parsed.password
        or port not in (None, 443)
        or not (
            host in {"drive.google.com", "docs.google.com", "drive.usercontent.google.com"}
            or host.endswith(".googleusercontent.com")
        )
    ):
        raise PublicDriveError("Public Drive request or redirect targets a disallowed host")


class _PublicRedirects(HTTPRedirectHandler):
    max_redirections = 5
    max_repeats = 2

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _decode_js_string(literal: str) -> str:
    escapes = {
        "\\\\": "\\",
        "\\'": "'",
        '\\"': '"',
        "\\/": "/",
        "\\n": "\n",
        "\\r": "\r",
        "\\t": "\t",
        "\\b": "\b",
        "\\f": "\f",
    }

    def decode(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith(("\\x", "\\u")):
            return chr(int(token[2:], 16))
        if token not in escapes:
            raise PublicDriveError("Unsupported escape in public folder metadata")
        return escapes[token]

    text = _ESCAPES.sub(decode, literal[1:-1])
    return text.encode("utf-16", errors="surrogatepass").decode("utf-16")


def parse_public_folder(html: str, folder_id: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse only known metadata fields, reject unknown/partial/changed HTML."""
    try:
        soup = BeautifulSoup(html, "html.parser")
        scripts = [script.get_text() for script in soup.find_all("script")]
        matches = [match for script in scripts for match in _BOOTSTRAP.finditer(script)]
        if len(matches) != 1:
            raise PublicDriveError("Public folder metadata missing; sign-in or layout change")
        data = json.loads(_decode_js_string(matches[0].group(1)))
        if not isinstance(data, list) or len(data) < 4 or not isinstance(data[0], list):
            raise PublicDriveError("Unrecognized public folder metadata schema")
        rows = data[0]
        if len(rows) >= _PUBLIC_PAGE_BOUNDARY or any(v is not None for v in data[1:4]):
            raise PublicDriveError("Public folder listing may be incomplete; use Drive API auth")
        items = []
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) < 4
                or not all(isinstance(row[i], str) and row[i] for i in (0, 2, 3))
                or not _ID.fullmatch(row[0])
                or not isinstance(row[1], list)
                or folder_id not in row[1]
                or "/" not in row[3]
            ):
                raise PublicDriveError("Unrecognized public folder entry")
            item = {
                "id": row[0],
                "name": row[2],
                "mimeType": row[3],
                "webViewLink": f"https://drive.google.com/file/d/{row[0]}/view",
            }
            if len(row) > 13 and isinstance(row[13], int) and row[13] >= 0:
                item["size"] = row[13]
            items.append(item)
        ids = {item["id"] for item in items}
        visible_ids = {node["data-id"] for node in soup.select('[role="row"][data-id]')}
        if len(ids) != len(items) or ids != visible_ids:
            raise PublicDriveError("Public folder metadata and visible listing disagree")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        # UI suffix is localized; use the visible folder name, but never a server URL.
        name = re.split(r"\s+[–—-]\s+", title, maxsplit=1)[0].strip() or folder_id
        return name, items
    except PublicDriveError:
        raise
    except (ValueError, TypeError, IndexError, UnicodeError) as exc:
        raise PublicDriveError("Invalid public folder metadata") from exc


class PublicGoogleDriveSource(GoogleDriveSource):
    """Use the same KB/source identity and normalization as authenticated Drive."""

    supports_deletion_reconciliation = False

    def __init__(self, config: GDriveSourceConfig, **kwargs: Any) -> None:
        if config.auth_mode != GDriveAuthMode.PUBLIC:
            raise ValueError("Anonymous Drive source requires auth_mode: public")
        super().__init__(config, **kwargs)
        # No CookieProcessor / auth handler; each request is anonymous.
        self._opener = build_opener(_PublicRedirects())
        self._request_lock = asyncio.Lock()
        self._last_request = 0.0

    def _read_public(self, url: str, limit: int) -> PublicResponse:
        validate_public_url(url)
        request = Request(
            url,
            headers={
                "User-Agent": "KnowledgeBot/0.1 (public Drive reader)",
                "Accept-Encoding": "identity",
            },
        )
        with self._opener.open(request, timeout=self._config.public_timeout_s) as response:
            validate_public_url(response.url)
            length = response.headers.get("Content-Length")
            if length and int(length) > limit:
                raise PublicDriveError("Public Drive response exceeds configured byte limit")
            body = response.read(limit + 1)
            if len(body) > limit:
                raise PublicDriveError("Public Drive response exceeds configured byte limit")
            return PublicResponse(
                body,
                response.headers.get_content_type(),
                response.headers.get("Content-Disposition", ""),
            )

    async def _request_public(self, url: str, limit: int) -> PublicResponse:
        async with self._request_lock:
            for attempt in range(self._max_retries + 1):
                delay = self._config.public_request_delay_seconds - (
                    time.monotonic() - self._last_request
                )
                if delay > 0:
                    await asyncio.sleep(delay)
                self._last_request = time.monotonic()
                try:
                    return await asyncio.to_thread(self._read_public, url, limit)
                except HTTPError as exc:
                    if exc.code not in (429, 500, 502, 503, 504) or attempt == self._max_retries:
                        raise
                    wait = self._retry_base_delay * 2**attempt
                    hint = exc.headers.get("Retry-After", "") if exc.headers else ""
                    if hint.isdigit():
                        wait = max(wait, min(float(hint), 120.0))
                    exc.close()
                    await asyncio.sleep(min(wait, 120.0))
                except URLError, TimeoutError:
                    if attempt == self._max_retries:
                        raise
                    await asyncio.sleep(min(self._retry_base_delay * 2**attempt, 120.0))
        raise PublicDriveError("Public Drive request exhausted retries")

    async def _folder(self, folder_id: str) -> tuple[str, list[dict[str, Any]]]:
        if not _ID.fullmatch(folder_id):
            raise PublicDriveError("Invalid public Drive folder ID")
        response = await self._request_public(
            f"https://drive.google.com/drive/folders/{folder_id}",
            self._config.public_max_listing_bytes,
        )
        if response.content_type != "text/html":
            raise PublicDriveError("Public folder did not return HTML")
        return parse_public_folder(response.body.decode("utf-8"), folder_id)

    async def _inventory(self) -> list[tuple[dict[str, Any], str]]:
        queue = deque((folder, "", 0) for folder in self._config.root_folder_ids)
        visited, files, inventory = set(), set(), []
        count = 0
        while queue:
            folder, parent_path, depth = queue.popleft()
            if folder in visited:
                continue
            visited.add(folder)
            name, children = await self._folder(folder)
            path = f"{parent_path}/{name}" if parent_path else name
            count += len(children)
            if count > self._config.public_max_items:
                raise PublicDriveError("Public Drive item budget exceeded; nothing truncated")
            for item in children:
                if item["mimeType"] == GDRIVE_FOLDER_MIME:
                    if item["id"] in visited:
                        continue
                    if depth >= self._config.public_max_depth:
                        raise PublicDriveError(
                            "Public Drive depth budget exceeded; nothing truncated"
                        )
                    queue.append((item["id"], path, depth + 1))
                elif item["id"] not in files:
                    files.add(item["id"])
                    inventory.append((item, path))
        return inventory

    async def _download_media(self, file_id: str) -> bytes:
        if not _ID.fullmatch(file_id):
            raise PublicDriveError("Invalid public Drive file ID")
        response = await self._request_public(
            f"https://drive.google.com/uc?export=download&id={file_id}",
            max(self._max_markdown_bytes, self._max_code_bytes),
        )
        if response.content_type == "text/html" or response.body.lstrip().lower().startswith(
            (b"<!doctype html", b"<html")
        ):
            raise PublicDriveError(
                "Public file returned a login/confirmation/HTML page, not file data"
            )
        return response.body

    async def _fetch_gdoc_markdown(self, file_id: str) -> tuple[str, str]:
        if not _ID.fullmatch(file_id):
            raise PublicDriveError("Invalid public Google Docs file ID")
        # HTML export retains headings and links and is available without the API.
        response = await self._request_public(
            f"https://docs.google.com/document/d/{file_id}/export?format=html",
            self._max_markdown_bytes,
        )
        if (
            response.content_type != "text/html"
            or "attachment" not in response.content_disposition.lower()
        ):
            raise PublicDriveError("Public Google Doc is not accessible as an HTML export")
        soup = BeautifulSoup(response.body, "html.parser")
        if soup.select('input[type="password"], form[action*="accounts.google.com"]'):
            raise PublicDriveError("Google Docs export returned an authentication page")
        return _convert_html_to_markdown(response.body.decode("utf-8-sig")), "text/html"

    async def healthcheck(self) -> bool:
        try:
            await self._inventory()
            return True
        except Exception:
            logger.warning("Anonymous Google Drive inventory check failed", exc_info=True)
            return False

    async def list_documents(self) -> AsyncIterator[NormalizedDocument]:
        # Traverse the full bounded inventory BEFORE yielding. Listing failures
        # cannot be mistaken for an authoritative empty or shortened folder.
        inventory = await self._inventory()
        indexed = 0
        for item, path in inventory:
            doc = await self._build_document(item, path)
            if doc is not None:
                indexed += 1
                yield doc.model_copy(
                    update={
                        "source_modified_at": None,
                        "metadata": {**doc.metadata, "gdrive_access_mode": "public"},
                    }
                )
        logger.info(
            "Anonymous Drive inventory processed",
            extra={
                "kb_id": self.kb_id,
                "source_id": self.source_id,
                "listed_files": len(inventory),
                "supported_documents": indexed,
                "skipped_files": len(inventory) - indexed,
            },
        )
