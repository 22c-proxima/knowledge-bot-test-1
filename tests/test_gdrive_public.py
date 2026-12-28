"""No-network anonymous Drive tests: parser, bounds, access failures and isolation."""

from __future__ import annotations

import json
import unittest
from email.message import Message
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request

from pydantic import ValidationError

from shared.config import SourcesConfig
from shared.contracts import GDriveSourceConfig
from syncer.runner import SyncerRunner, build_sources
from syncer.sources.gdrive import GDRIVE_DOC_MIME, GDRIVE_FOLDER_MIME, GoogleDriveSource
from syncer.sources.gdrive_public import (
    PublicDriveError,
    PublicGoogleDriveSource,
    PublicResponse,
    _PublicRedirects,
    parse_public_folder,
    validate_public_url,
)

ROOT = "folder_A"


def entry(fid="file_A", name="Example.md", mime="text/markdown", parent=ROOT):
    return [fid, [parent], name, mime]


def page(rows=None, continuation=None, visible=None, title="Example – Google Drive"):
    rows = [entry()] if rows is None else rows
    data = json.dumps([rows, continuation, None, None, []], ensure_ascii=True)
    literal = "'" + "".join(f"\\u{ord(ch):04x}" for ch in data) + "'"
    ids = [row[0] for row in rows] if visible is None else visible
    dom = "".join(f'<tr role="row" data-id="{fid}"></tr>' for fid in ids)
    return (
        f"<html><title>{title}</title>"
        f"<script>window['_DRIVE_ivd'] = {literal};</script>{dom}</html>"
    )


def source(**kwargs):
    cfg = GDriveSourceConfig(
        auth_mode="public",
        kb_id="was_mvp",
        source_id="drive",
        root_folder_ids=[ROOT],
        **({"public_request_delay_seconds": 0} | kwargs),
    )
    return PublicGoogleDriveSource(cfg)


class ParserTests(unittest.TestCase):
    def test_unicode_quotes_and_emoji_are_data_not_javascript(self):
        name = "План 'MVP' 😀.md"
        with patch("builtins.eval", side_effect=AssertionError("Must never eval page JavaScript")):
            title, items = parse_public_folder(page([entry(name=name)]), ROOT)
        self.assertEqual(title, "Example")
        self.assertEqual(items[0]["name"], name)
        self.assertEqual(items[0]["id"], "file_A")

    def test_empty_folder_requires_real_metadata(self):
        self.assertEqual(parse_public_folder(page([]), ROOT)[1], [])
        for html in ("<html>Sign in</html>", '<script>window["_DRIVE_ivd"] = "not JSON";</script>'):
            with self.subTest(html=html), self.assertRaises(PublicDriveError):
                parse_public_folder(html, ROOT)

    def test_incomplete_ambiguous_or_malformed_listing_is_rejected(self):
        cases = [
            page(continuation="more"),
            page(visible=[]),
            page([entry(parent="other")]),
            page([entry(fid="../bad")]),
            page([entry(), entry()]),
            page([entry(fid=f"f{i}") for i in range(50)]),
            page([["bad"]], visible=[]),
        ]
        for html in cases:
            with self.subTest(html=html[:80]), self.assertRaises(PublicDriveError):
                parse_public_folder(html, ROOT)

    def test_credentials_free_mode_is_selectable_and_auth_modes_preserved(self):
        for mode in ("public", "service_account", "oauth2"):
            cfg = GDriveSourceConfig(auth_mode=mode, root_folder_ids=[ROOT])
            result = build_sources(SourcesConfig(enabled=[cfg]))[0]
            self.assertIsInstance(
                result, PublicGoogleDriveSource if mode == "public" else GoogleDriveSource
            )
        for kwargs in (
            {"public_max_depth": -1},
            {"public_max_items": 0},
            {"public_timeout_s": 0},
            {"public_max_listing_bytes": 12},
            {"public_request_delay_seconds": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                source(**kwargs)

    def test_redirects_allow_only_https_google_download_hosts(self):
        for url in (
            "https://drive.google.com/uc?id=x",
            "https://docs.google.com/document/d/x/export",
            "https://drive.usercontent.google.com/download",
            "https://abc.googleusercontent.com/a",
        ):
            validate_public_url(url)
        for url in (
            "http://drive.google.com/a",
            "https://accounts.google.com/login",
            "http://127.0.0.1/",
            "https://drive.google.com.evil.invalid/a",
            "https://googleusercontent.com.evil.invalid/a",
            "https://user:password@drive.google.com/a",
            "https://drive.google.com:8443/a",
        ):
            with self.subTest(url=url), self.assertRaises(PublicDriveError):
                validate_public_url(url)
        with self.assertRaises(PublicDriveError):
            _PublicRedirects().redirect_request(
                Request("https://drive.google.com/a"),
                None,
                302,
                "",
                {},
                "https://accounts.google.com/login",
            )


class AnonymousSourceTests(unittest.IsolatedAsyncioTestCase):
    async def test_nested_inventory_and_normalization_never_load_credentials(self):
        obj = source()
        obj._folder = AsyncMock(
            side_effect=[
                ("Root", [{"id": "sub", "name": "Nested", "mimeType": GDRIVE_FOLDER_MIME}]),
                ("Nested", [{"id": "file_A", "name": "Test.md", "mimeType": "text/markdown"}]),
            ]
        )
        obj._request_public = AsyncMock(
            return_value=PublicResponse(b"# Test\r\n\r\nContent", "application/octet-stream")
        )
        with patch.object(obj, "_load_credentials", side_effect=AssertionError("No credentials")):
            docs = [doc async for doc in obj.list_documents()]
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].kb_id, "was_mvp")
        self.assertEqual(docs[0].source_id, "drive")
        self.assertEqual(docs[0].doc_id, "kb:was_mvp:gdrive:drive:file_A")
        self.assertEqual(docs[0].folder_path, "Root/Nested")
        self.assertEqual(docs[0].raw_content, "# Test\n\nContent")
        self.assertIsNone(docs[0].source_modified_at)

    async def test_item_and_depth_limits_fail_before_any_download(self):
        for kwargs in ({"public_max_depth": 0}, {"public_max_items": 1}):
            obj = source(**kwargs)
            obj._folder = AsyncMock(
                return_value=(
                    "Root",
                    [
                        {"id": "file_A", "name": "a.md", "mimeType": "text/markdown"},
                        {"id": "nested", "name": "Sub", "mimeType": GDRIVE_FOLDER_MIME},
                    ],
                )
            )
            obj._download_media = AsyncMock()
            with self.subTest(kwargs=kwargs), self.assertRaises(PublicDriveError):
                _ = [doc async for doc in obj.list_documents()]
            obj._download_media.assert_not_awaited()

    async def test_closed_nested_folder_aborts_inventory_before_download(self):
        obj = source()
        obj._folder = AsyncMock(
            side_effect=[
                (
                    "Root",
                    [
                        {"id": "f", "name": "a.md", "mimeType": "text/markdown"},
                        {"id": "sub", "name": "Sub", "mimeType": GDRIVE_FOLDER_MIME},
                    ],
                ),
                PublicDriveError("Sign in"),
            ]
        )
        obj._download_media = AsyncMock()
        with self.assertRaises(PublicDriveError):
            _ = [doc async for doc in obj.list_documents()]
        obj._download_media.assert_not_awaited()

    async def test_login_confirmation_pages_are_not_documents(self):
        obj = source()
        for response in (
            PublicResponse(b"Sign in", "text/html"),
            PublicResponse(b"<!DOCTYPE html><form>Confirm</form>", "application/octet-stream"),
        ):
            obj._request_public = AsyncMock(return_value=response)
            with self.subTest(response=response), self.assertRaises(PublicDriveError):
                await obj._download_media("file_A")
        obj._request_public = AsyncMock(
            side_effect=HTTPError("https://drive.google.com/a", 403, "Forbidden", {}, None)
        )
        with self.assertRaises(HTTPError):
            await obj._download_media("file_A")

    async def test_html_gdoc_export_and_access_failure(self):
        obj = source()
        obj._request_public = AsyncMock(
            return_value=PublicResponse(
                b"<html><body><h1>Title</h1><p>Content</p></body></html>",
                "text/html",
                'attachment; filename="doc.html"',
            )
        )
        doc = await obj._build_document(
            {"id": "doc_A", "name": "Test", "mimeType": GDRIVE_DOC_MIME}, "Root"
        )
        self.assertIn("# Title", doc.raw_content)
        obj._request_public.return_value = PublicResponse(b"<html>Sign in</html>", "text/html")
        with self.assertRaises(PublicDriveError):
            await obj._fetch_gdoc_markdown("doc_A")

    async def test_successful_and_failed_public_sources_never_reconcile_deletions(self):
        for fail in (False, True):
            obj = source()
            obj._inventory = AsyncMock(
                side_effect=PublicDriveError("incomplete") if fail else None, return_value=[]
            )
            repo = SimpleNamespace(mark_deleted_missing=AsyncMock(), upsert_document=AsyncMock())
            root = SimpleNamespace(for_kb=lambda kb, bound_repo=repo: bound_repo)
            result = await SyncerRunner(root, [obj]).run_once()
            self.assertEqual(result.total_errors, int(fail))
            repo.mark_deleted_missing.assert_not_awaited()

    async def test_unsupported_formats_are_not_downloaded(self):
        obj = source()
        obj._inventory = AsyncMock(
            return_value=[
                ({"id": "file_A", "name": "archive.tar.gz", "mimeType": "application/gzip"}, "Root")
            ]
        )
        obj._download_media = AsyncMock()
        self.assertEqual([doc async for doc in obj.list_documents()], [])
        obj._download_media.assert_not_awaited()

    async def test_transient_errors_retry_but_forbidden_does_not(self):
        obj = source(max_retries=2)
        obj._read_public = MagicMock(
            side_effect=[
                HTTPError("url", 429, "Slow down", {"Retry-After": "1"}, None),
                PublicResponse(b"ok", "text/plain"),
            ]
        )
        with patch("syncer.sources.gdrive_public.asyncio.sleep", new_callable=AsyncMock):
            result = await obj._request_public("https://drive.google.com/a", 100)
        self.assertEqual(result.body, b"ok")
        self.assertEqual(obj._read_public.call_count, 2)
        obj._read_public = MagicMock(side_effect=HTTPError("url", 403, "Forbidden", {}, None))
        with self.assertRaises(HTTPError):
            await obj._request_public("https://drive.google.com/a", 100)
        self.assertEqual(obj._read_public.call_count, 1)

    def test_stream_is_bounded_and_no_authorization_or_cookies_are_sent(self):
        obj = source()
        response = MagicMock()
        response.url = "https://drive.usercontent.google.com/download"
        response.headers = Message()
        response.headers["Content-Type"] = "application/octet-stream"
        response.read.return_value = b"too long"
        obj._opener = MagicMock()
        obj._opener.open.return_value.__enter__.return_value = response
        with self.assertRaises(PublicDriveError):
            obj._read_public("https://drive.google.com/uc?id=file_A", 4)
        response.read.assert_called_once_with(5)
        request = obj._opener.open.call_args.args[0]
        self.assertFalse(
            any(
                k.lower() in {"authorization", "cookie", "x-goog-api-key"}
                for k, v in request.header_items()
            )
        )
        response.headers["Content-Length"] = "9999"
        response.read.reset_mock()
        with self.assertRaises(PublicDriveError):
            obj._read_public("https://drive.google.com/uc?id=file_A", 4)
        response.read.assert_not_called()
