"""No-network MediaWiki snapshot, policy, content and attribution tests."""

from __future__ import annotations

import unittest
from email.message import Message
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from pydantic import ValidationError

from shared.config import RetrievalConfig, SourcesConfig
from shared.contracts import MediaWikiSourceConfig, SourceAttribution
from syncer.runner import SyncerRunner, build_sources
from syncer.sources.mediawiki import MediaWikiError, MediaWikiSource, render_wikitext
from tg_bot.formatter import format_sources_block
from tg_bot.rag import RAGPipeline, build_citations
from tg_bot.repository import ParentSectionRecord

API = "https://wiki.example/wiki/api.php"
LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"


def config(**kwargs):
    return MediaWikiSourceConfig(
        **(
            {
                "kb_id": "rationality",
                "source_id": "wiki",
                "api_url": API,
                "expected_license": "CC-BY-SA-3.0",
                "license_url": LICENSE,
                "request_interval_seconds": 0,
                "min_sync_interval_seconds": 0,
            }
            | kwargs
        )
    )


def page(pid=1, rid=10, title="Example"):
    return {
        "pageid": pid,
        "ns": 0,
        "title": title,
        "fullurl": f"https://wiki.example/wiki/{title}",
        "revisions": [{"revid": rid, "timestamp": "2026-01-01T00:00:00Z"}],
    }


def rev(rid=10, text="== Heading ==\nTest article", **kwargs):
    return {
        "revid": rid,
        "timestamp": "2026-01-01T00:00:00Z",
        "contentmodel": "wikitext",
        "content": text,
        **kwargs,
    }


def revision_response(pages=None):
    return {
        "query": {"pages": pages if pages is not None else [{"pageid": 1, "revisions": [rev()]}]}
    }


def attr():
    return SourceAttribution(
        license_name="CC-BY-SA-3.0",
        license_url=LICENSE,
        attribution_url="https://wiki.example/wiki/index.php?curid=1&action=history",
        revision_url="https://wiki.example/wiki/index.php?oldid=10",
        changes="Markup converted",
    )


class ConfigurationAndRenderingTests(unittest.TestCase):
    def test_factory_and_public_endpoint_validation(self):
        self.assertIsInstance(build_sources(SourcesConfig(enabled=[config()]))[0], MediaWikiSource)
        for url in (
            "http://wiki.example/wiki/api.php",
            "https://u:p@wiki.example/wiki/api.php",
            "https://wiki.example/wiki/api.php?token=secret",
            "https://wiki.example/a.html",
            "https://wiki.example:wrong/wiki/api.php",
        ):
            with self.subTest(url=url), self.assertRaises(ValidationError):
                config(api_url=url)

    def test_budgets_and_license_are_explicit(self):
        for kwargs in (
            {"max_pages": 0},
            {"batch_size": 0},
            {"batch_size": 51},
            {"expected_license": ""},
            {"max_response_bytes": 1},
            {"max_article_bytes": 1},
            {"request_timeout_s": 0},
            {"request_interval_seconds": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                config(**kwargs)

    def test_literal_text_preserves_headings_and_drops_media_and_templates(self):
        raw = (
            "== Тема ==\nТекст [[Статья|ссылки]]. {{Unknown|DO_NOT_ASSERT}}\n"
            "[[Файл:hidden.png]]\n<score>NOTES</score><audio>MEDIA</audio>\n<math>x^2</math>"
        )
        text = render_wikitext(raw)
        self.assertIn("## Тема", text)
        self.assertIn("Текст ссылки", text)
        self.assertIn("x^2", text)
        for omitted in ("DO_NOT_ASSERT", "hidden.png", "NOTES", "MEDIA"):
            self.assertNotIn(omitted, text)

    def test_heading_placeholders_cannot_collide_with_content(self):
        self.assertIn("KBGH_MARKER_0_END", render_wikitext("KBGH_MARKER_0_END\n== Header =="))
        self.assertIn("## Header", render_wikitext("KBGH_MARKER_0_END\n== Header =="))

    def test_attribution_is_rendered_once_per_document_and_escaped(self):
        from tg_bot.rag import Citation

        citations = [
            Citation(doc_id="doc", section_id=uuid4(), title="Example", attribution=attr())
            for _ in range(2)
        ]
        html = format_sources_block(citations)
        self.assertEqual(html.count("авторы и история"), 1)
        self.assertIn("CC-BY-SA-3.0", html)
        self.assertIn("oldid=10", html)
        unsafe = attr().model_copy(
            update={"license_name": "<bad>", "license_url": "javascript:bad", "changes": "<script>"}
        )
        html = format_sources_block([citations[0].model_copy(update={"attribution": unsafe})])
        self.assertNotIn("javascript:", html)
        self.assertIn("&lt;bad&gt;", html)
        self.assertIn("&lt;script&gt;", html)

    def test_shared_changes_are_compact_but_each_document_keeps_credit(self):
        from tg_bot.rag import Citation

        first = attr()
        second = first.model_copy(
            update={
                "revision_url": "https://wiki.example/wiki/index.php?oldid=20",
                "attribution_url": "https://wiki.example/wiki/index.php?curid=2&action=history",
            }
        )
        citations = [
            Citation(
                doc_id=str(i),
                section_id=uuid4(),
                title=f"Doc {i}",
                source_url=a.revision_url,
                attribution=a,
            )
            for i, a in enumerate((first, second))
        ]
        html = format_sources_block(citations)
        self.assertEqual(html.count("Markup converted"), 1)
        self.assertEqual(html.count("авторы и история"), 2)
        self.assertEqual(html.count("CC-BY-SA-3.0"), 2)
        self.assertEqual(html.count("oldid=10"), 1)
        self.assertEqual(html.count("oldid=20"), 1)
        self.assertNotIn(">версия</a>", html)

    def test_different_changes_remain_attached_to_their_documents(self):
        from tg_bot.rag import Citation

        first = attr()
        second = first.model_copy(update={"changes": "Different conversion"})
        html = format_sources_block(
            [
                Citation(
                    doc_id=str(i),
                    section_id=uuid4(),
                    title=f"Doc {i}",
                    source_url="https://wiki.example/wiki/Live",
                    attribution=a,
                )
                for i, a in enumerate((first, second))
            ]
        )
        self.assertEqual(html.count("Markup converted"), 1)
        self.assertEqual(html.count("Different conversion"), 1)
        self.assertEqual(html.count(">версия</a>"), 2)
        self.assertNotIn("Примечание к лицензированным", html)

    def test_mixed_sources_do_not_get_falsely_relicensed(self):
        from tg_bot.rag import Citation

        legacy = Citation(
            doc_id="own",
            section_id=uuid4(),
            title="Own notes",
            source_url="https://own.example/notes",
        )
        wiki = Citation(
            doc_id="wiki",
            section_id=uuid4(),
            title="Wiki",
            source_url=attr().revision_url,
            attribution=attr(),
        )
        html = format_sources_block([legacy, wiki])
        self.assertEqual(html.count("CC-BY-SA-3.0"), 1)
        self.assertEqual(html.count("авторы и история"), 1)
        self.assertIn("Примечание к лицензированным источникам", html)
        self.assertIn("Own notes", html)


class SnapshotTests(unittest.IsolatedAsyncioTestCase):
    def source(self, **kwargs):
        src = MediaWikiSource(config(**kwargs))
        src._site_policy = AsyncMock(return_value="ru")
        return src

    async def test_inventory_pagination_pinned_batch_and_scope(self):
        src = self.source(excluded_titles=["Excluded"])
        src._api = AsyncMock(
            side_effect=[
                {
                    "query": {"pages": [page()]},
                    "continue": {"gapcontinue": "B", "continue": "gapcontinue||"},
                },
                {"query": {"pages": [page(2, 20, "Excluded")]}},
                revision_response(),
            ]
        )
        docs = [doc async for doc in src.list_documents()]
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].doc_id, "kb:rationality:web:wiki:page:1")
        self.assertEqual(docs[0].metadata["revision_id"], 10)
        self.assertIn("## Heading", docs[0].raw_content)
        self.assertIn("oldid=10", docs[0].metadata["attribution"]["revision_url"])
        self.assertEqual(src._api.await_args_list[-1].kwargs["revids"], "10")
        self.assertEqual(src._api.await_args_list[1].kwargs["gapcontinue"], "B")

    async def test_failure_never_yields_partial_snapshot(self):
        src = self.source(batch_size=1)
        src._inventory = AsyncMock(return_value=[page(), page(2, 20, "Second")])
        src._revision_batch = AsyncMock(side_effect=[{10: rev()}, MediaWikiError("unreadable")])
        yielded = []
        with self.assertRaises(MediaWikiError):
            async for doc in src.list_documents():
                yielded.append(doc)
        self.assertEqual(yielded, [])
        self.assertIsNone(src._last_success)

    async def test_pagination_loop_limits_and_wrong_namespace_fail(self):
        for reply in (
            {"query": {"pages": [page(), page(2, 20)]}},
            {"query": {"pages": [{**page(), "ns": 2}]}},
            {"query": {"pages": [{**page(), "fullurl": "https://other.example/a"}]}},
            {"query": {"pages": []}, "continue": {"action": "unexpected"}},
        ):
            src = self.source(max_pages=1)
            src._api = AsyncMock(return_value=reply)
            with self.subTest(reply=reply), self.assertRaises(MediaWikiError):
                await src._inventory()
        src = self.source()
        src._api = AsyncMock(
            side_effect=[
                {"query": {"pages": []}, "continue": {"gapcontinue": "same"}},
                {"query": {"pages": []}, "continue": {"gapcontinue": "same"}},
            ]
        )
        with self.assertRaises(MediaWikiError):
            await src._inventory()

    async def test_missing_wrong_or_hidden_revisions_are_not_accepted(self):
        cases = [
            revision_response([]),
            revision_response([{"pageid": 2, "revisions": [rev()]}]),
            revision_response([{"pageid": 1, "revisions": [rev(11)]}]),
            revision_response([{"pageid": 1, "revisions": [rev(texthidden=True)]}]),
            revision_response([{"pageid": 1, "revisions": [rev(contentmodel="javascript")]}]),
            revision_response([{"pageid": 1, "revisions": [rev(text="x" * 1025)]}]),
        ]
        for response in cases:
            src = self.source(max_article_bytes=1024)
            src._api = AsyncMock(return_value=response)
            with self.subTest(response=response), self.assertRaises(MediaWikiError):
                await src._revision_batch([page()])

    async def test_cache_skips_network_and_unchanged_revision_bodies(self):
        src = self.source(min_sync_interval_seconds=100)
        src._inventory = AsyncMock(return_value=[page()])
        src._revision_batch = AsyncMock(return_value={10: rev()})
        first = [doc async for doc in src.list_documents()]
        second = [doc async for doc in src.list_documents()]
        self.assertEqual(first, second)
        src._site_policy.assert_awaited_once()
        src._last_success = 0
        third = [doc async for doc in src.list_documents()]
        self.assertEqual(third, first)
        src._revision_batch.assert_awaited_once()
        src._last_success = 0
        src._inventory.return_value = [page(title="Renamed")]
        renamed = [doc async for doc in src.list_documents()]
        self.assertEqual(renamed[0].title, "Renamed")
        self.assertEqual(renamed[0].doc_id, first[0].doc_id)
        self.assertTrue(renamed[0].source_url.endswith("/Renamed"))
        src._revision_batch.assert_awaited_once()

    async def test_stable_page_identity_survives_renaming(self):
        src = self.source()
        first = src._document(page(), rev(), "ru")
        renamed = src._document(page(title="Renamed"), rev(11, text="Changed"), "ru")
        self.assertEqual(first.doc_id, renamed.doc_id)
        self.assertNotEqual(first.content_hash, renamed.content_hash)
        self.assertNotEqual(first.metadata["attribution"], renamed.metadata["attribution"])

    async def test_failed_snapshot_does_not_reconcile_existing_documents(self):
        src = self.source()
        src._inventory = AsyncMock(side_effect=MediaWikiError("truncated inventory"))
        repo = SimpleNamespace(upsert_document=AsyncMock(), mark_deleted_missing=AsyncMock())
        result = await SyncerRunner(SimpleNamespace(for_kb=lambda kb: repo), [src]).run_once()
        self.assertEqual(result.total_errors, 1)
        repo.mark_deleted_missing.assert_not_awaited()

    async def test_attribution_survives_parent_expansion_and_citations(self):
        parent = ParentSectionRecord(
            kb_id="rationality",
            section_id=uuid4(),
            doc_id="doc",
            doc_version=1,
            section_order=0,
            content="Text",
            token_count=1,
            title="Example",
            doc_kind="markdown",
            attribution=attr(),
        )
        repo = SimpleNamespace(fetch_parent_sections=AsyncMock(return_value=[parent]))
        rag = RAGPipeline(
            kb_id="rationality",
            qdrant=MagicMock(),
            collection_name="wiki",
            llm=MagicMock(),
            repository=repo,
            retrieval_config=RetrievalConfig(),
        )
        contexts = await rag.fetch_contexts_by_section_ids([parent.section_id])
        self.assertEqual(build_citations(contexts)[0].attribution, attr())


class PolicyAndTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_robots_and_license_required_before_inventory(self):
        src = MediaWikiSource(config())
        src._request = AsyncMock(return_value=b"User-agent: *\nCrawl-delay: 10\nAllow: /\n")
        src._api = AsyncMock(
            return_value={
                "query": {
                    "rightsinfo": {"text": "CC-BY-SA-3.0"},
                    "general": {"server": "https://wiki.example", "lang": "ru"},
                }
            }
        )
        self.assertEqual(await src._site_policy(), "ru")
        self.assertEqual(src._delay, 10)
        src._api.return_value = {"query": {"rightsinfo": {"text": "Unlicensed"}}}
        with self.assertRaises(MediaWikiError):
            await src._site_policy()
        src._request.return_value = b"User-agent: *\nDisallow: /wiki/\n"
        with self.assertRaises(MediaWikiError):
            await src._site_policy()

    async def test_api_errors_and_bad_json_are_not_empty_success(self):
        for payload in (
            b"<html>Login</html>",
            b"[]",
            b'{"error":{"code":"readapidenied"}}',
            b'{"warnings":{"x":"unrecognized"}}',
        ):
            src = MediaWikiSource(config())
            src._request = AsyncMock(return_value=payload)
            with self.subTest(payload=payload), self.assertRaises(MediaWikiError):
                await src._api(action="query")

    async def test_maxlag_is_bounded_and_retryable(self):
        src = MediaWikiSource(config(max_retries=1))
        src._request = AsyncMock(side_effect=[b'{"error":{"code":"maxlag"}}', b'{"query":{}}'])
        with patch("syncer.sources.mediawiki.asyncio.sleep", new_callable=AsyncMock):
            self.assertIn("query", await src._api(action="query"))
        self.assertEqual(src._request.await_count, 2)

    def test_https_origin_and_bounded_response(self):
        src = MediaWikiSource(config(max_response_bytes=1024))
        for url in (
            "http://wiki.example/wiki/api.php",
            "https://evil.example/api.php",
            "https://u:p@wiki.example/wiki/api.php",
        ):
            with self.subTest(url=url), self.assertRaises(MediaWikiError):
                src._validate_url(url)
        response = MagicMock()
        response.url = API
        response.headers = Message()
        response.read.return_value = b"x" * 1025
        src._opener = MagicMock()
        src._opener.open.return_value.__enter__.return_value = response
        with self.assertRaises(MediaWikiError):
            src._read_url(API)
        response.read.assert_called_once_with(1025)
