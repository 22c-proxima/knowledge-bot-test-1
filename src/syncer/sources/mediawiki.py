"""Public MediaWiki source: robots, declared license, complete inventory, pinned revisions.

Only main-namespace wikitext is read. No browser, generic link crawler, template
execution, image/audio downloads, user profiles or external linked websites.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

import mwparserfromhell
from mwparserfromhell.nodes import Heading

from shared.contracts import (
    DocKind,
    MediaWikiSourceConfig,
    NormalizedDocument,
    SourceAttribution,
    SourceType,
)
from shared.logging import get_logger
from syncer.sources.local_md import compute_content_hash, normalize_text

logger = get_logger(__name__)
_USER_AGENT = "KnowledgeBot/0.1 (public MediaWiki knowledge source)"
_RETRY_STATUSES = {429, 500, 502, 503, 504}


class MediaWikiError(RuntimeError):
    """The source is not a complete, permitted, validated wiki snapshot."""


def render_wikitext(raw: str) -> str:
    """Extract literal revision text, not a full server-side template renderer."""
    marker = "KBGH_MARKER_"
    while marker in raw:
        marker += "X"
    headings = {}
    code = mwparserfromhell.parse(raw)
    for tag in list(code.filter_tags()):
        if str(tag.tag).lower() in {
            "script",
            "style",
            "iframe",
            "audio",
            "video",
            "score",
            "gallery",
            "poem",
        } and code.contains(tag):
            code.remove(tag)
    for tag in list(code.filter_tags()):
        if (
            str(tag.tag).lower() in {"math", "ref"}
            and tag.contents is not None
            and code.contains(tag)
        ):
            code.replace(tag, str(tag.contents))
    for link in list(code.filter_wikilinks()):
        title = str(link.title).lstrip(":").strip().lower()
        if title.startswith(
            ("file:", "image:", "файл:", "изображение:", "category:", "категория:")
        ) and code.contains(link):
            code.remove(link)
    # Templates are neither expanded nor fetched. Retaining executable-looking
    # template parameters as assertions would be misleading; strip them explicitly.
    for template in list(code.filter_templates()):
        if code.contains(template):
            code.remove(template)
    for heading in list(code.filter_headings()):
        if isinstance(heading, Heading) and code.contains(heading):
            title = heading.title.strip_code().strip()
            token = marker + str(len(headings)) + "_END"
            headings[token] = f"\n{'#' * heading.level} {title}\n"
            code.replace(heading, token)
    text = code.strip_code(normalize=True, collapse=True)
    for token, heading in headings.items():
        text = text.replace(token, heading)
    # Drop table layout controls, retaining the literal text of cells.
    text = re.sub(r"(?m)^\s*(?:\{\|[^\n]*|\|\}|\|-)[^\n]*$", "", text)
    text = re.sub(r"(?m)^\s*[|!]\s*", "", text).replace("!!", " | ").replace("||", " | ")
    return normalize_text(text)


class _Redirects(HTTPRedirectHandler):
    max_redirections = 4
    max_repeats = 2

    def __init__(self, validate):
        super().__init__()
        self._validate = validate

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._validate(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class MediaWikiSource:
    """Read a bounded snapshot of namespace 0 through the configured HTTPS API."""

    supports_deletion_reconciliation = True

    def __init__(self, config: MediaWikiSourceConfig) -> None:
        self._config = config
        parsed = urlsplit(config.api_url)
        self._origin = (parsed.scheme, parsed.hostname, parsed.port or 443)
        self._base = f"https://{parsed.netloc}"
        self._script = config.api_url.rsplit("/", 1)[0] + "/index.php"
        self._robots: RobotFileParser | None = None
        self._delay = config.request_interval_seconds
        self._last_request = 0.0
        self._request_lock = asyncio.Lock()
        self._snapshot_lock = asyncio.Lock()
        self._opener = build_opener(_Redirects(self._validate_url))
        self._last_success: float | None = None
        self._documents: dict[tuple[int, int], NormalizedDocument] = {}

    @property
    def kb_id(self) -> str:
        return self._config.kb_id

    @property
    def source_id(self) -> str:
        return self._config.source_id

    @property
    def source_type(self) -> SourceType:
        return SourceType.WEB

    def _validate_url(self, url: str) -> None:
        try:
            parsed = urlsplit(url)
            origin = (parsed.scheme, parsed.hostname, parsed.port or 443)
        except ValueError as exc:
            raise MediaWikiError("Invalid wiki URL") from exc
        if origin != self._origin or parsed.username or parsed.password or parsed.fragment:
            raise MediaWikiError(
                "Wiki request or link targets another origin or includes credentials"
            )
        if self._robots is not None and not self._robots.can_fetch(_USER_AGENT, url):
            raise MediaWikiError("Wiki URL is disallowed by robots.txt")

    def _read_url(self, url: str) -> bytes:
        self._validate_url(url)
        req = Request(url, headers={"User-Agent": _USER_AGENT, "Accept-Encoding": "identity"})
        limit = self._config.max_response_bytes
        with self._opener.open(req, timeout=self._config.request_timeout_s) as response:
            self._validate_url(response.url)
            declared = response.headers.get("Content-Length")
            if declared and int(declared) > limit:
                raise MediaWikiError("Wiki response exceeds configured byte limit")
            body = response.read(limit + 1)
            if len(body) > limit:
                raise MediaWikiError("Wiki response exceeds configured byte limit")
            return body

    async def _request(self, url: str) -> bytes:
        async with self._request_lock:
            for attempt in range(self._config.max_retries + 1):
                delay = self._delay - (time.monotonic() - self._last_request)
                if delay > 0:
                    await asyncio.sleep(delay)
                self._last_request = time.monotonic()
                try:
                    return await asyncio.to_thread(self._read_url, url)
                except HTTPError as exc:
                    if exc.code not in _RETRY_STATUSES or attempt == self._config.max_retries:
                        raise
                    hint = exc.headers.get("Retry-After", "") if exc.headers else ""
                    delay = self._config.retry_base_delay_seconds * 2**attempt
                    if hint.isdigit():
                        delay = max(delay, min(float(hint), 120.0))
                    exc.close()
                    await asyncio.sleep(min(delay, 120.0))
                except URLError, TimeoutError:
                    if attempt == self._config.max_retries:
                        raise
                    await asyncio.sleep(
                        min(self._config.retry_base_delay_seconds * 2**attempt, 120.0)
                    )
        raise MediaWikiError("Wiki request retries exhausted")

    async def _api(self, **params: Any) -> dict:
        query = {
            "format": "json",
            "formatversion": 2,
            "maxlag": self._config.maxlag_seconds,
            **params,
        }
        url = self._config.api_url + "?" + urlencode(query)
        for attempt in range(self._config.max_retries + 1):
            raw = await self._request(url)
            try:
                data = json.loads(raw)
            except (ValueError, UnicodeError) as exc:
                raise MediaWikiError("Wiki API did not return valid JSON") from exc
            if not isinstance(data, dict):
                raise MediaWikiError("Invalid wiki API response")
            error = data.get("error")
            if error:
                code = error.get("code") if isinstance(error, dict) else "unknown"
                if code in {"maxlag", "ratelimited"} and attempt < self._config.max_retries:
                    await asyncio.sleep(
                        min(self._config.retry_base_delay_seconds * 2**attempt, 120.0)
                    )
                    continue
                raise MediaWikiError(f"Wiki API error: {code}")
            if data.get("warnings"):
                raise MediaWikiError("Wiki API rejected/ignored a requested parameter")
            return data
        raise MediaWikiError("Wiki API retries exhausted")

    async def _site_policy(self) -> str:
        # robots is rechecked once per refreshed snapshot, not for cached polls.
        self._robots = None
        try:
            body = await self._request(self._base + "/robots.txt")
            rules = body.decode("utf-8-sig").splitlines()
        except HTTPError as exc:
            if exc.code != 404:
                raise MediaWikiError("Cannot verify robots.txt access") from exc
            exc.close()
            rules = ["User-agent: *", "Allow: /"]
        robots = RobotFileParser()
        robots.parse(rules)
        self._robots = robots
        self._validate_url(self._config.api_url)
        crawl_delay = robots.crawl_delay(_USER_AGENT) or robots.crawl_delay("*") or 0
        rate = robots.request_rate(_USER_AGENT) or robots.request_rate("*")
        self._delay = max(
            self._config.request_interval_seconds,
            float(crawl_delay),
            rate.seconds / rate.requests if rate and rate.requests else 0,
        )
        info = await self._api(action="query", meta="siteinfo", siprop="rightsinfo|general")
        rights = info.get("query", {}).get("rightsinfo", {})
        if rights.get("text") != self._config.expected_license:
            raise MediaWikiError(
                "Wiki license is missing or differs from the explicitly verified license"
            )
        general = info.get("query", {}).get("general", {})
        server = general.get("server", self._base)
        self._validate_url(server)
        return str(general.get("lang") or "")

    async def _inventory(self) -> list[dict]:
        pages: dict[int, dict] = {}
        tokens: set[str] = set()
        continuation: dict[str, Any] = {}
        excluded = set(self._config.excluded_titles)
        scanned = 0
        while True:
            data = await self._api(
                action="query",
                generator="allpages",
                gapnamespace=0,
                gapfilterredir="nonredirects",
                gaplimit=50,
                prop="info|revisions",
                rvprop="ids|timestamp",
                inprop="url",
                **continuation,
            )
            chunk = data.get("query", {}).get("pages")
            if chunk is None and "batchcomplete" in data and not data.get("continue"):
                chunk = []
            if not isinstance(chunk, list):
                raise MediaWikiError("Wiki inventory is missing its pages list")
            scanned += len(chunk)
            if scanned > self._config.max_pages:
                raise MediaWikiError("Wiki page budget exceeded; inventory is not truncated")
            for page in chunk:
                if (
                    not isinstance(page, dict)
                    or page.get("ns") != 0
                    or page.get("missing")
                    or "redirect" in page
                ):
                    raise MediaWikiError(
                        "Unexpected namespace, missing page or redirect in wiki inventory"
                    )
                pid, title = page.get("pageid"), page.get("title")
                revs = page.get("revisions")
                if (
                    not isinstance(pid, int)
                    or pid <= 0
                    or not isinstance(title, str)
                    or not isinstance(revs, list)
                    or len(revs) != 1
                    or not isinstance(revs[0].get("revid"), int)
                    or not isinstance(page.get("fullurl"), str)
                ):
                    raise MediaWikiError("Incomplete wiki inventory entry")
                if title in excluded:
                    continue
                self._validate_url(page["fullurl"])
                if pid in pages:
                    raise MediaWikiError("Duplicate wiki page in paginated inventory")
                pages[pid] = page
            continuation = data.get("continue", {})
            if not continuation:
                break
            if not isinstance(continuation, dict) or any(
                k not in {"continue", "gapcontinue"} for k in continuation
            ):
                raise MediaWikiError("Unexpected wiki continuation parameters")
            token = json.dumps(continuation, sort_keys=True)
            if token in tokens:
                raise MediaWikiError("Wiki continuation repeated; inventory is incomplete")
            tokens.add(token)
        return list(pages.values())

    async def _revision_batch(self, pages: list[dict]) -> dict[int, dict]:
        expected = {p["revisions"][0]["revid"]: p["pageid"] for p in pages}
        data = await self._api(
            action="query",
            prop="revisions",
            revids="|".join(map(str, expected)),
            rvprop="ids|timestamp|content",
        )
        found = {}
        result = data.get("query", {}).get("pages")
        if not isinstance(result, list) or data.get("continue"):
            raise MediaWikiError("Wiki revision batch is incomplete")
        for page in result:
            for revision in page.get("revisions", []):
                rid = revision.get("revid")
                if rid not in expected or expected[rid] != page.get("pageid") or rid in found:
                    raise MediaWikiError("Revision does not belong to the requested wiki page")
                if revision.get("contentmodel", "wikitext") != "wikitext":
                    raise MediaWikiError("Unsupported wiki content model")
                content = revision.get("content", revision.get("*"))
                if content is None:
                    slot = revision.get("slots", {}).get("main", {})
                    content = slot.get("content", slot.get("*"))
                if not isinstance(content, str) or any(
                    k in revision for k in ("texthidden", "suppressed")
                ):
                    raise MediaWikiError("Requested wiki revision is not publicly readable")
                if len(content.encode("utf-8")) > self._config.max_article_bytes:
                    raise MediaWikiError("Wiki article exceeds configured byte limit")
                found[rid] = {**revision, "content": content}
        if set(found) != set(expected):
            raise MediaWikiError("Wiki API omitted one or more requested revisions")
        return found

    def _document(self, page: dict, revision: dict, language: str) -> NormalizedDocument | None:
        text = render_wikitext(revision["content"])
        if not text.strip():
            return None
        rid, pid = revision["revid"], page["pageid"]
        revision_url = self._script + "?" + urlencode({"oldid": rid})
        history = self._script + "?" + urlencode({"curid": pid, "action": "history"})
        attr = SourceAttribution(
            license_name=self._config.expected_license,
            license_url=self._config.license_url,
            attribution_url=history,
            revision_url=revision_url,
            changes="Вики-разметка преобразована в Markdown; шаблоны и медиа опущены.",
        )
        try:
            modified = datetime.fromisoformat(revision["timestamp"].replace("Z", "+00:00"))
            if modified.tzinfo is None:
                modified = modified.replace(tzinfo=UTC)
        except (KeyError, TypeError, ValueError) as exc:
            raise MediaWikiError("Wiki revision timestamp is invalid") from exc
        return NormalizedDocument(
            kb_id=self.kb_id,
            source_id=self.source_id,
            source_type=SourceType.WEB,
            external_id=f"page:{pid}",
            title=page["title"],
            raw_content=text,
            content_hash=compute_content_hash(text),
            doc_kind=DocKind.MARKDOWN,
            source_url=page["fullurl"],
            source_modified_at=modified,
            language=language or None,
            folder_path="MediaWiki",
            metadata={
                "adapter": "mediawiki",
                "page_id": pid,
                "revision_id": rid,
                "api_url": self._config.api_url,
                "extraction": "literal_wikitext_without_templates_or_media",
                "attribution": attr.model_dump(),
            },
        )

    async def _snapshot(self) -> list[NormalizedDocument]:
        async with self._snapshot_lock:
            if (
                self._last_success is not None
                and time.monotonic() - self._last_success < self._config.min_sync_interval_seconds
            ):
                return list(self._documents.values())
            language = await self._site_policy()
            pages = await self._inventory()
            fresh = {}
            pending = []
            for page in pages:
                key = (page["pageid"], page["revisions"][0]["revid"])
                if key in self._documents:
                    fresh[key] = self._documents[key].model_copy(
                        update={"title": page["title"], "source_url": page["fullurl"]}
                    )
                else:
                    pending.append(page)
            for start in range(0, len(pending), self._config.batch_size):
                batch = pending[start : start + self._config.batch_size]
                revisions = await self._revision_batch(batch)
                for page in batch:
                    key = (page["pageid"], page["revisions"][0]["revid"])
                    doc = self._document(page, revisions[key[1]], language)
                    if doc is not None:
                        fresh[key] = doc
            # Never expose a partial inventory on HTTP/schema/license/content errors.
            self._documents = fresh
            self._last_success = time.monotonic()
            logger.info(
                "MediaWiki snapshot refreshed",
                extra={
                    "kb_id": self.kb_id,
                    "source_id": self.source_id,
                    "inventory_pages": len(pages),
                    "documents": len(fresh),
                    "revisions_fetched": len(pending),
                    "request_interval_seconds": self._delay,
                },
            )
            return list(fresh.values())

    async def list_documents(self) -> AsyncIterator[NormalizedDocument]:
        for doc in await self._snapshot():
            yield doc

    async def healthcheck(self) -> bool:
        try:
            await self._snapshot()
            return True
        except Exception:
            logger.warning("MediaWiki source healthcheck failed", exc_info=True)
            return False
