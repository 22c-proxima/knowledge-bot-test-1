"""Google Drive KnowledgeSource supporting Service Account and OAuth2 auth modes."""

from __future__ import annotations

import asyncio
import io
import json
import os
import random
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from google.auth.credentials import Credentials as BaseGoogleCredentials
from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials as OAuth2Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload
from markdownify import markdownify as html_to_markdown

from shared.config import DEFAULT_CODE_EXTENSIONS
from shared.contracts import (
    DocKind,
    GDriveAuthMode,
    GDriveSourceConfig,
    NormalizedDocument,
    SourceType,
)
from shared.logging import get_logger
from syncer.sources.local_md import (
    compute_content_hash,
    detect_file_classification,
    normalize_text,
)

logger = get_logger(__name__)

DRIVE_READONLY_SCOPES: tuple[str, ...] = ("https://www.googleapis.com/auth/drive.readonly",)
GDRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
GDRIVE_DOC_MIME = "application/vnd.google-apps.document"
GDRIVE_SHORTCUT_MIME = "application/vnd.google-apps.shortcut"

_TRANSIENT_HTTP_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_RATE_LIMIT_REASONS: frozenset[str] = frozenset(
    {"rateLimitExceeded", "userRateLimitExceeded", "backendError", "internalError"}
)


def _load_json_payload_from_env(env_var_name: str) -> dict[str, Any]:
    """Load credentials JSON either from an inline JSON string or a file path in `env_var_name`."""
    raw_value = os.environ.get(env_var_name, "").strip()
    if not raw_value:
        raise ValueError(
            f"Google Drive credentials environment variable '{env_var_name}' is not set."
        )

    if raw_value.startswith("{"):
        parsed = json.loads(raw_value)
    else:
        cred_path = Path(raw_value)
        if not cred_path.is_file():
            raise FileNotFoundError(
                f"Google Drive credentials file specified by '{env_var_name}' "
                f"does not exist: {cred_path}"
            )
        with cred_path.open("r", encoding="utf-8") as fh:
            parsed = json.load(fh)

    if not isinstance(parsed, dict):
        raise ValueError(f"Google Drive credentials in '{env_var_name}' must be a JSON object.")
    return parsed


def _parse_rfc3339(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _is_retryable_http_error(exc: HttpError) -> bool:
    status = int(getattr(exc.resp, "status", 0) or 0)
    if status in _TRANSIENT_HTTP_STATUSES:
        return True
    if status == 403:
        try:
            payload = json.loads(exc.content.decode("utf-8", errors="ignore"))
            errors = payload.get("error", {}).get("errors", [])
            return any(err.get("reason") in _RATE_LIMIT_REASONS for err in errors)
        except Exception:
            return False
    return False


def _extract_retry_after(exc: HttpError) -> float | None:
    headers = getattr(exc, "resp", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") if hasattr(headers, "get") else None
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def _convert_html_to_markdown(html_text: str) -> str:
    """Convert exported Google Docs HTML into clean Markdown."""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    body = soup.body if soup.body is not None else soup
    md_text = str(html_to_markdown(str(body), heading_style="ATX"))
    return normalize_text(md_text)


def _decode_utf8_safe(raw_bytes: bytes) -> str | None:
    if b"\x00" in raw_bytes:
        return None
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None


class GoogleDriveSource:
    """Read-only Google Drive KnowledgeSource with Service Account and OAuth2 support."""

    def __init__(
        self,
        config: GDriveSourceConfig,
        *,
        code_extensions: Sequence[str] = DEFAULT_CODE_EXTENSIONS,
        max_code_bytes: int = 65_536,
        max_markdown_bytes: int | None = None,
        max_retries: int | None = None,
        retry_base_delay: float | None = None,
    ) -> None:
        self._config = config
        self._code_extensions: frozenset[str] = frozenset(
            ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in code_extensions
        )
        self._max_code_bytes = max_code_bytes
        self._max_markdown_bytes = (
            max_markdown_bytes if max_markdown_bytes is not None else config.max_markdown_bytes
        )
        self._max_retries = max_retries if max_retries is not None else config.max_retries
        self._retry_base_delay = (
            retry_base_delay if retry_base_delay is not None else config.retry_base_delay_seconds
        )

        self._lock = threading.Lock()
        self._credentials: BaseGoogleCredentials | None = None
        self._service: Any = None

    @property
    def kb_id(self) -> str:
        return self._config.kb_id

    @property
    def source_id(self) -> str:
        return self._config.source_id

    @property
    def source_type(self) -> SourceType:
        return SourceType.GDRIVE

    def _load_credentials(self) -> BaseGoogleCredentials:
        if self._config.auth_mode == GDriveAuthMode.PUBLIC:
            raise ValueError("Use PublicGoogleDriveSource for anonymous access")
        info = _load_json_payload_from_env(self._config.credentials_env)

        if self._config.auth_mode == GDriveAuthMode.SERVICE_ACCOUNT:
            return service_account.Credentials.from_service_account_info(
                info,
                scopes=list(DRIVE_READONLY_SCOPES),
            )

        # OAuth2 authorized_user mode: keep refreshed tokens in memory only so
        # read-only containers (`/run/secrets/gdrive:ro`) never fail on disk writes.
        creds = OAuth2Credentials.from_authorized_user_info(
            info,
            scopes=list(DRIVE_READONLY_SCOPES),
        )
        if not creds.refresh_token and not creds.valid:
            raise ValueError(
                f"OAuth2 credentials in '{self._config.credentials_env}' are expired "
                "and missing a 'refresh_token'."
            )
        return creds

    def _ensure_credentials_fresh_locked(self) -> BaseGoogleCredentials:
        if self._credentials is None:
            self._credentials = self._load_credentials()

        creds = self._credentials
        if not creds.valid:
            if isinstance(creds, OAuth2Credentials) and not creds.refresh_token:
                raise ValueError(
                    "Google OAuth2 access token expired and no refresh_token is available."
                )
            logger.debug(
                "Refreshing Google Drive credentials in memory",
                extra={"auth_mode": self._config.auth_mode.value},
            )
            creds.refresh(Request())
        return creds

    def _get_service_locked(self) -> Any:
        creds = self._ensure_credentials_fresh_locked()
        if self._service is None:
            # cache_discovery=False is mandatory for read_only containers.
            self._service = build(
                "drive",
                "v3",
                credentials=creds,
                cache_discovery=False,
            )
        return self._service

    async def _call_api[T](self, operation_name: str, func: Callable[[Any], T]) -> T:
        """Execute a blocking Google Drive API operation in a thread with retry/backoff."""
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                return await asyncio.to_thread(self._run_locked, func)
            except HttpError as exc:
                last_exc = exc
                if not _is_retryable_http_error(exc) or attempt >= self._max_retries:
                    raise
                retry_after = _extract_retry_after(exc)
                delay = (
                    retry_after
                    if retry_after is not None
                    else self._retry_base_delay * (2**attempt) + random.uniform(0.0, 0.5)
                )
                logger.warning(
                    "Transient Google Drive HTTP error; retrying",
                    extra={
                        "operation": operation_name,
                        "status": getattr(exc.resp, "status", None),
                        "attempt": attempt + 1,
                        "delay_s": round(delay, 2),
                    },
                )
                await asyncio.sleep(delay)
            except (TimeoutError, ConnectionError, OSError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise
                delay = self._retry_base_delay * (2**attempt) + random.uniform(0.0, 0.5)
                logger.warning(
                    "Transient Google Drive transport error; retrying",
                    extra={
                        "operation": operation_name,
                        "error": str(exc),
                        "attempt": attempt + 1,
                        "delay_s": round(delay, 2),
                    },
                )
                await asyncio.sleep(delay)

        assert last_exc is not None
        raise last_exc

    def _run_locked[T](self, func: Callable[[Any], T]) -> T:
        with self._lock:
            service = self._get_service_locked()
            return func(service)

    def _drive_list_kwargs(self) -> dict[str, Any]:
        if self._config.include_shared_drives:
            return {
                "supportsAllDrives": True,
                "includeItemsFromAllDrives": True,
            }
        return {}

    def _drive_get_kwargs(self) -> dict[str, Any]:
        if self._config.include_shared_drives:
            return {"supportsAllDrives": True}
        return {}

    async def healthcheck(self) -> bool:
        """Verify credentials and accessibility of configured Google Drive root folders."""
        try:
            root_id = self._config.root_folder_ids[0]
            meta = await self._get_file_metadata(root_id)
            return bool(meta and not meta.get("trashed", False))
        except Exception:
            logger.exception("GoogleDriveSource healthcheck failed")
            return False

    async def _get_file_metadata(self, file_id: str) -> dict[str, Any]:
        fields = "id,name,mimeType,modifiedTime,size,webViewLink,trashed,shortcutDetails"
        extra = self._drive_get_kwargs()

        def _op(service: Any) -> dict[str, Any]:
            result: dict[str, Any] = (
                service.files().get(fileId=file_id, fields=fields, **extra).execute()
            )
            return result

        return await self._call_api(f"files.get({file_id})", _op)

    async def _list_folder_children(self, folder_id: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page_token: str | None = None
        fields = (
            "nextPageToken,"
            "files(id,name,mimeType,modifiedTime,size,webViewLink,trashed,shortcutDetails)"
        )
        extra = self._drive_list_kwargs()

        while True:
            token = page_token

            def _op(service: Any, current_token: str | None = token) -> dict[str, Any]:
                req_kwargs: dict[str, Any] = {
                    "q": f"'{folder_id}' in parents and trashed = false",
                    "fields": fields,
                    "pageSize": 100,
                    "orderBy": "folder,name",
                    **extra,
                }
                if current_token:
                    req_kwargs["pageToken"] = current_token
                result: dict[str, Any] = service.files().list(**req_kwargs).execute()
                return result

            page = await self._call_api(f"files.list({folder_id})", _op)
            items.extend(page.get("files", []))
            page_token = page.get("nextPageToken")
            if not page_token:
                break

        return items

    async def _export_gdoc(self, file_id: str, mime_type: str) -> bytes:
        def _op(service: Any) -> bytes:
            request = service.files().export_media(fileId=file_id, mimeType=mime_type)
            buf = io.BytesIO()
            downloader = MediaIoBaseDownload(buf, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            return buf.getvalue()

        return await self._call_api(f"files.export_media({file_id},{mime_type})", _op)

    async def _download_media(self, file_id: str) -> bytes:
        extra = self._drive_get_kwargs()

        def _op(service: Any) -> bytes:
            request = service.files().get_media(fileId=file_id, **extra)
            buf = io.BytesIO()
            downloader = MediaIoBaseDownload(buf, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            return buf.getvalue()

        return await self._call_api(f"files.get_media({file_id})", _op)

    async def _resolve_shortcut(self, item: dict[str, Any]) -> dict[str, Any] | None:
        details = item.get("shortcutDetails") or {}
        target_id = details.get("targetId")
        if not target_id:
            return None
        try:
            target = await self._get_file_metadata(str(target_id))
        except HttpError as exc:
            logger.warning(
                "Skipping inaccessible Google Drive shortcut target",
                extra={
                    "shortcut_id": item.get("id"),
                    "target_id": target_id,
                    "status": getattr(exc.resp, "status", None),
                },
            )
            return None
        if target.get("trashed", False):
            return None
        return target

    async def _fetch_gdoc_markdown(self, file_id: str) -> tuple[str, str]:
        """Export a Google Doc as Markdown (converting HTML when configured or required)."""
        preferred_mime = self._config.export_gdocs_as
        if preferred_mime == "text/markdown":
            try:
                raw_bytes = await self._export_gdoc(file_id, "text/markdown")
                return normalize_text(raw_bytes.decode("utf-8-sig")), "text/markdown"
            except HttpError as exc:
                status = int(getattr(exc.resp, "status", 0) or 0)
                if status not in (400, 403, 415):
                    raise
                logger.warning(
                    "Native text/markdown export failed; falling back to text/html conversion",
                    extra={"file_id": file_id, "status": status},
                )

        html_bytes = await self._export_gdoc(file_id, "text/html")
        html_text = html_bytes.decode("utf-8-sig", errors="replace")
        return _convert_html_to_markdown(html_text), "text/html"

    async def _build_document(
        self,
        item: dict[str, Any],
        folder_path: str,
    ) -> NormalizedDocument | None:
        file_id = str(item["id"])
        name = str(item.get("name") or file_id)
        mime_type = str(item.get("mimeType") or "")
        web_view_link = item.get("webViewLink")
        modified_at = _parse_rfc3339(item.get("modifiedTime"))

        if mime_type == GDRIVE_DOC_MIME:
            markdown, exported_from = await self._fetch_gdoc_markdown(file_id)
            source_url = (
                str(web_view_link)
                if web_view_link
                else f"https://docs.google.com/document/d/{file_id}/edit"
            )
            return NormalizedDocument(
                kb_id=self.kb_id,
                source_id=self.source_id,
                source_type=SourceType.GDRIVE,
                external_id=file_id,
                title=name,
                raw_content=markdown,
                content_hash=compute_content_hash(markdown),
                doc_kind=DocKind.MARKDOWN,
                mime_type="text/markdown",
                language=None,
                folder_path=folder_path,
                source_url=source_url,
                source_modified_at=modified_at,
                metadata={
                    "gdrive_mime_type": mime_type,
                    "export_mime_type": exported_from,
                },
            )

        # Ignore other native Google Workspace apps (Sheets, Slides, Forms, Drawings, etc.)
        if mime_type.startswith("application/vnd.google-apps."):
            logger.debug(
                "Skipping unsupported Google Workspace file",
                extra={"file_id": file_id, "file_name": name, "mime_type": mime_type},
            )
            return None

        classification = detect_file_classification(name, self._code_extensions)
        if classification is None and mime_type == "text/markdown":
            classification = (DocKind.MARKDOWN, None, "text/markdown")

        if classification is None:
            logger.debug(
                "Skipping unsupported Google Drive file",
                extra={"file_id": file_id, "file_name": name, "mime_type": mime_type},
            )
            return None

        doc_kind, language, resolved_mime = classification
        size_limit = self._max_code_bytes if doc_kind == DocKind.CODE else self._max_markdown_bytes

        raw_size = item.get("size")
        if raw_size is not None:
            try:
                declared_size = int(raw_size)
                if declared_size > size_limit:
                    logger.warning(
                        "Skipping Google Drive file exceeding size limit",
                        extra={
                            "file_id": file_id,
                            "file_name": name,
                            "size_bytes": declared_size,
                            "limit_bytes": size_limit,
                        },
                    )
                    return None
            except TypeError, ValueError:
                pass

        raw_bytes = await self._download_media(file_id)
        if len(raw_bytes) > size_limit:
            logger.warning(
                "Skipping downloaded Google Drive file exceeding size limit",
                extra={
                    "file_id": file_id,
                    "file_name": name,
                    "size_bytes": len(raw_bytes),
                    "limit_bytes": size_limit,
                },
            )
            return None

        decoded = _decode_utf8_safe(raw_bytes)
        if decoded is None:
            logger.warning(
                "Skipping binary or non-UTF-8 Google Drive file",
                extra={"file_id": file_id, "file_name": name},
            )
            return None

        normalized = normalize_text(decoded)
        source_url = str(web_view_link) if web_view_link else None

        return NormalizedDocument(
            kb_id=self.kb_id,
            source_id=self.source_id,
            source_type=SourceType.GDRIVE,
            external_id=file_id,
            title=name,
            raw_content=normalized,
            content_hash=compute_content_hash(normalized),
            doc_kind=doc_kind,
            mime_type=resolved_mime,
            language=language,
            folder_path=folder_path,
            source_url=source_url,
            source_modified_at=modified_at,
            metadata={
                "gdrive_mime_type": mime_type,
                "size_bytes": len(raw_bytes),
            },
        )

    async def list_documents(self) -> AsyncIterator[NormalizedDocument]:
        """Recursively traverse configured root folders and yield normalized documents."""
        queue: deque[tuple[str, str]] = deque()
        visited_folders: set[str] = set()
        seen_file_ids: set[str] = set()

        for root_id in self._config.root_folder_ids:
            if root_id in visited_folders:
                continue
            meta = await self._get_file_metadata(root_id)
            if meta.get("trashed", False):
                logger.warning(
                    "Configured Google Drive root folder is trashed; skipping",
                    extra={"root_folder_id": root_id},
                )
                continue
            root_name = str(meta.get("name") or root_id).strip("/")
            visited_folders.add(root_id)
            queue.append((root_id, root_name))

        while queue:
            folder_id, folder_path = queue.popleft()
            children = await self._list_folder_children(folder_id)

            for raw_item in children:
                if raw_item.get("trashed", False):
                    continue

                item = raw_item
                if item.get("mimeType") == GDRIVE_SHORTCUT_MIME:
                    resolved = await self._resolve_shortcut(item)
                    if resolved is None:
                        continue
                    item = resolved

                item_id = str(item["id"])
                mime_type = str(item.get("mimeType") or "")

                if mime_type == GDRIVE_FOLDER_MIME:
                    if item_id not in visited_folders:
                        visited_folders.add(item_id)
                        sub_name = str(item.get("name") or item_id).strip("/")
                        sub_path = f"{folder_path}/{sub_name}" if folder_path else sub_name
                        queue.append((item_id, sub_path))
                    continue

                if item_id in seen_file_ids:
                    continue
                seen_file_ids.add(item_id)

                try:
                    doc = await self._build_document(item, folder_path)
                except HttpError as exc:
                    status = int(getattr(exc.resp, "status", 0) or 0)
                    # Individual file export size limit (e.g. >10MB GDoc) or forbidden single file:
                    # log and skip gracefully instead of aborting the whole folder traversal.
                    if status in (400, 403, 404):
                        logger.warning(
                            "Skipping Google Drive file due to API error",
                            extra={
                                "file_id": item_id,
                                "file_name": item.get("name"),
                                "status": status,
                                "error": str(exc),
                            },
                        )
                        continue
                    raise

                if doc is not None:
                    yield doc
