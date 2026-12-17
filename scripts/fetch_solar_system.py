"""Download a Russian Wikipedia corpus for local RAG experiments (standard library only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

API = "https://ru.wikipedia.org/w/api.php"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
ARTICLES = [
    ("01-solar-system", "Солнечная система"),
    ("02-sun", "Солнце"),
    ("03-mercury", "Меркурий"),
    ("04-venus", "Венера"),
    ("05-earth", "Земля"),
    ("06-mars", "Марс"),
    ("07-jupiter", "Юпитер"),
    ("08-saturn", "Сатурн"),
    ("09-uranus", "Уран (планета)"),
    ("10-neptune", "Нептун"),
    ("11-moon", "Луна"),
    ("12-phobos", "Фобос"),
    ("13-deimos", "Деймос"),
    ("14-io", "Ио (спутник)"),
    ("15-europa", "Европа (спутник)"),
    ("16-ganymede", "Ганимед (спутник)"),
    ("17-callisto", "Каллисто (спутник)"),
    ("18-titan", "Титан (спутник)"),
    ("19-enceladus", "Энцелад (спутник)"),
    ("20-triton", "Тритон (спутник)"),
    ("21-charon", "Харон (спутник)"),
    ("22-pluto", "Плутон"),
    ("23-ceres", "Церера"),
    ("24-eris", "Эрида"),
    ("25-haumea", "Хаумеа"),
    ("26-makemake", "Макемаке"),
    ("27-asteroids", "Астероид"),
    ("28-asteroid-belt", "Пояс астероидов"),
    ("29-vesta", "(4) Веста"),
    ("30-pallas", "(2) Паллада"),
    ("31-comets", "Комета"),
    ("32-halley", "Комета Галлея"),
    ("33-kuiper-belt", "Пояс Койпера"),
    ("34-scattered-disc", "Рассеянный диск"),
    ("35-oort-cloud", "Облако Оорта"),
    ("36-meteoroids", "Метеороид"),
    ("37-meteorites", "Метеорит"),
    ("38-solar-wind", "Солнечный ветер"),
    ("39-heliosphere", "Гелиосфера"),
    ("40-formation", "Формирование и эволюция Солнечной системы"),
]
OMIT_SECTIONS = {
    "см. также", "примечания", "комментарии", "источники", "литература", "ссылки",
    "библиография", "дополнительная литература",
}
HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")


def fetch(title: str) -> dict:
    params = {
        "action": "query", "prop": "extracts|info|revisions|pageprops", "explaintext": 1,
        "ppprop": "disambiguation",
        "inprop": "url", "rvprop": "ids|timestamp", "rvlimit": 1, "redirects": 1,
        "titles": title, "format": "json", "formatversion": 2, "maxlag": 5,
    }
    request = urllib.request.Request(
        API + "?" + urllib.parse.urlencode(params),
        headers={"User-Agent": "KnowledgeBotPoCCorpus/0.1 (local educational RAG corpus)"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = json.load(response)
            if "error" in data:
                raise RuntimeError(f"Wikipedia API: {data['error'].get('code')}")
            page = data["query"]["pages"][0]
            if "disambiguation" in page.get("pageprops", {}):
                raise ValueError(f"Disambiguation page, use a more specific title: {title}")
            if page.get("missing") or not page.get("extract"):
                raise ValueError(f"Missing article or extract: {title}")
            if len(page["extract"]) < 500:
                raise ValueError(f"Article is unexpectedly short: {title}")
            return page
        except (urllib.error.URLError, TimeoutError, RuntimeError) as error:
            if attempt == 3:
                raise
            delay = 2 ** (attempt + 1)
            if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                retry_after = error.headers.get("Retry-After", "30")
                delay = int(retry_after) if retry_after.isdigit() else 30
                print(f"Rate limit: waiting {delay}s before retrying {title}", flush=True)
            time.sleep(delay)
    raise AssertionError("unreachable")


def markdown_body(extract: str) -> tuple[str, list[str]]:
    lines = []
    omitted = []
    skip_level = None
    for line in extract.splitlines():
        match = HEADING.match(line.strip())
        if match:
            level, heading = len(match[1]), match[2].strip()
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None and heading.casefold() in OMIT_SECTIONS:
                omitted.append(heading)
                skip_level = level
            if skip_level is None:
                lines.append(f"{'#' * level} {heading}")
        elif skip_level is None:
            lines.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip(), omitted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    output = args.data_dir / "knowledge" / "solar-system"
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "Russian Wikipedia", "api": API, "license": "CC BY-SA 4.0",
        "license_url": LICENSE, "articles": [], "errors": [],
    }
    for slug, requested_title in ARTICLES:
        path = output / f"{slug}.md"
        try:
            # Resume interrupted downloads without re-requesting complete articles.
            if path.is_file():
                content = path.read_text(encoding="utf-8")
                _, raw_metadata, document = content.split("---\n", 2)
                metadata = dict(
                    (line.split(": ", 1)[0], json.loads(line.split(": ", 1)[1]))
                    for line in raw_metadata.strip().splitlines()
                )
                accepted_titles = {requested_title}
                if requested_title.endswith(" (спутник)"):
                    accepted_titles.add(requested_title.removesuffix(" (спутник)"))
                if metadata["title"] in accepted_titles and len(document) > 500:
                    body = document.strip().split("\n\n", 1)[1]
                    manifest["articles"].append(dict(
                        metadata, file=str(path.relative_to(args.data_dir)), bytes=path.stat().st_size,
                        characters=len(body), words=len(body.split()),
                        sections=len(re.findall(r"^#{2,6} ", body, re.M)),
                        omitted_sections=None,
                        sha256=hashlib.sha256(content.encode()).hexdigest(),
                    ))
                    print(f"CACHED {len(manifest['articles']):02d}/{len(ARTICLES)}: {metadata['title']}", flush=True)
                    continue
            page = fetch(requested_title)
            body, omitted = markdown_body(page["extract"])
            revision = page["revisions"][0]
            title = page["title"]
            source_url = page["fullurl"]
            oldid = f"https://ru.wikipedia.org/w/index.php?oldid={revision['revid']}"
            history = source_url + "?action=history"
            accessed = datetime.now(UTC).isoformat(timespec="seconds")
            # JSON strings are also valid YAML quoted scalars; no YAML dependency needed.
            metadata = {
                "title": title, "source": "Русская Википедия", "source_url": source_url,
                "source_revision_url": oldid, "source_revision_id": revision["revid"],
                "source_revision_timestamp": revision["timestamp"], "retrieved_at": accessed,
                "authors": "Участники Википедии; список авторов см. в истории статьи",
                "authors_url": history, "license": "CC BY-SA 4.0", "license_url": LICENSE,
                "changes": "Plain-text extract; headings converted to Markdown; bibliography sections omitted",
            }
            frontmatter = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in metadata.items())
            content = f"---\n{frontmatter}\n---\n\n# {title}\n\n{body}\n"
            path = output / f"{slug}.md"
            path.write_text(content, encoding="utf-8")
            record = dict(metadata, file=str(path.relative_to(args.data_dir)),
                          bytes=path.stat().st_size, characters=len(body),
                          words=len(body.split()), sections=len(re.findall(r"^#{2,6} ", body, re.M)),
                          omitted_sections=omitted,
                          sha256=hashlib.sha256(content.encode()).hexdigest())
            manifest["articles"].append(record)
            print(f"OK {len(manifest['articles']):02d}/{len(ARTICLES)}: {title} ({len(body):,} chars)", flush=True)
        except Exception as error:
            manifest["errors"].append({"title": requested_title, "error": str(error)})
            print(f"FAILED: {requested_title}: {error}", flush=True)
        time.sleep(2.0)
    manifest["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    manifest["totals"] = {
        "documents": len(manifest["articles"]),
        **{key: sum(a[key] for a in manifest["articles"])
           for key in ("bytes", "characters", "words", "sections")},
    }
    sources = args.data_dir / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    (sources / "solar-system-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["totals"], ensure_ascii=False), flush=True)
    return 1 if manifest["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
