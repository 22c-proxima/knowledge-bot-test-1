"""Check the live RAG index using the bot's read-only KB role, without Telegram.

Inside the Compose network:
    python scripts/compose.py run --rm --no-deps --entrypoint python tg-bot \
        -m tg_bot.check_index --generate

Only the optional --generate flag calls the answer model. Each search calls embeddings.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import warnings
from datetime import UTC, datetime

from shared.config import load_config
from shared.db import DatabasePool
from shared.llm import LLMClient
from shared.qdrant_schema import create_qdrant_client
from tg_bot.rag import RAGPipeline
from tg_bot.repository import BotRepository

QUESTIONS = [
    ("Откуда Солнце получает энергию?", ["02-sun.md"]),
    ("Как называются два спутника Марса?", ["06-mars.md", "12-phobos.md", "13-deimos.md"]),
    ("Из чего состоят кольца Сатурна?", ["08-saturn.md"]),
    ("Есть ли под поверхностью Европы океан?", ["15-europa.md"]),
    ("Как часто комета Галлея возвращается к Солнцу?", ["32-halley.md"]),
    ("Доказано ли существование облака Оорта?", ["35-oort-cloud.md"]),
]


async def check(generate: bool) -> dict:
    cfg = load_config()
    warnings.filterwarnings("ignore", message="Api key is used with an insecure connection.*")
    qdrant = create_qdrant_client(
        cfg.env.qdrant_url, cfg.env.get_qdrant_api_key(), timeout=cfg.env.qdrant_timeout_s
    )
    try:
        async with (
            DatabasePool(cfg.resolve_postgres_dsn("bot")) as pool,
            LLMClient(cfg.app.llm) as llm,
        ):
            repository = BotRepository(pool)
            pipeline = RAGPipeline(
                qdrant=qdrant,
                collection_name=cfg.qdrant_collection_name,
                llm=llm,
                repository=repository,
                retrieval_config=cfg.app.retrieval,
            )
            async with pool.scoped("default").connection() as conn, conn.cursor() as cur:
                await cur.execute("""
                    SELECT count(*) AS documents,
                           count(*) FILTER (WHERE indexed_version = sync_version AND NOT is_deleted) AS indexed
                    FROM source_documents
                """)
                counts = await cur.fetchone()
                await cur.execute("SELECT count(*) AS parents FROM doc_sections")
                parents = await cur.fetchone()
            collection = await qdrant.get_collection(cfg.qdrant_collection_name)
            report = {
                "checked_at": datetime.now(UTC).isoformat(),
                "collection": cfg.qdrant_collection_name,
                "counts": dict(counts, **parents, vectors=collection.points_count),
                "queries": [],
            }
            for question, expected in QUESTIONS:
                retrieval = await pipeline.retrieve(question)
                docs = list(dict.fromkeys(ctx.doc_id for ctx in retrieval.contexts))
                item = {
                    "question": question,
                    "expected_any": expected,
                    "documents": docs,
                    "gating_score": retrieval.gating_score,
                    "expected_source_found": any(
                        doc.endswith(path) for doc in docs for path in expected
                    ),
                }
                report["queries"].append(item)
                if generate and question == "Как часто комета Галлея возвращается к Солнцу?":
                    answer = await pipeline.generate_answer(
                        question, retrieval.contexts, retrieval=retrieval
                    )
                    report["sample_answer"] = {
                        "question": question,
                        "answer": answer.answer_markdown,
                        "sources": [citation.doc_id for citation in answer.citations],
                        "tokens": answer.usage.total_tokens,
                    }
            report["passed"] = sum(item["expected_source_found"] for item in report["queries"])
            report["total"] = len(QUESTIONS)
            return report
    finally:
        await qdrant.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    try:
        report = asyncio.run(check(args.generate))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return (
            0
            if report["passed"] == report["total"]
            and report["counts"]["documents"] == report["counts"]["indexed"]
            else 1
        )
    except Exception as error:
        print(
            json.dumps(
                {"error": type(error).__name__, "http_status": getattr(error, "status_code", None)}
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
