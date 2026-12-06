"""Fetch CVPR papers from arXiv, download their PDFs and convert them to Markdown.

Uses the official arXiv API (Atom feed) rather than scraping HTML listing pages, and
waits between requests as arXiv's API terms ask.
"""

from __future__ import annotations

import json
import re
import time

import feedparser
import requests
from tqdm import tqdm

from . import config

API_URL = "https://export.arxiv.org/api/query"
HEADERS = {"User-Agent": "arxiv-graphrag-assistant/1.0 (research demo)"}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def fetch_metadata(query: str = config.ARXIV_QUERY, max_papers: int = config.MAX_PAPERS) -> list[dict]:
    papers: list[dict] = []
    page = 100
    for start in range(0, max_papers, page):
        params = {
            "search_query": query,
            "start": start,
            "max_results": min(page, max_papers - start),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        feed = feedparser.parse(resp.text)
        for e in feed.entries:
            arxiv_id = e.id.rsplit("/abs/", 1)[-1]
            base_id = re.sub(r"v\d+$", "", arxiv_id)
            pdf = next((l.href for l in e.links if l.get("type") == "application/pdf"), f"https://arxiv.org/pdf/{arxiv_id}")
            papers.append(
                {
                    "id": base_id,
                    "version_id": arxiv_id,
                    "title": _clean(e.title),
                    "abstract": _clean(e.summary),
                    "authors": [a.name for a in e.authors],
                    "published": e.published[:10],
                    "categories": [t.term for t in e.tags],
                    "comment": _clean(e.get("arxiv_comment", "")),
                    "pdf_url": pdf,
                    "url": f"https://arxiv.org/abs/{base_id}",
                }
            )
        if len(feed.entries) < params["max_results"]:
            break
        time.sleep(3)
    return papers


def download_and_parse(papers: list[dict]) -> list[dict]:
    import pymupdf4llm

    # The layout model (pymupdf-layout) gives slightly cleaner reading order but takes
    # 1-3 minutes per paper on a laptop CPU; the default text path takes ~3 seconds.
    pymupdf4llm.use_layout(config.PDF_LAYOUT)

    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    config.MARKDOWN_DIR.mkdir(parents=True, exist_ok=True)
    kept = []
    for p in tqdm(papers, desc="PDF -> Markdown"):
        pdf_path = config.PDF_DIR / f"{p['id']}.pdf"
        md_path = config.MARKDOWN_DIR / f"{p['id']}.md"
        try:
            if not pdf_path.exists():
                r = requests.get(p["pdf_url"], headers=HEADERS, timeout=120)
                r.raise_for_status()
                pdf_path.write_bytes(r.content)
                time.sleep(1)
            if not md_path.exists():
                md_path.write_text(pymupdf4llm.to_markdown(str(pdf_path), show_progress=False), encoding="utf-8")
            kept.append(p)
        except Exception as exc:  # a broken PDF should not stop the run
            print(f"skipping {p['id']}: {exc}")
    return kept


def run() -> list[dict]:
    papers = fetch_metadata()
    print(f"arXiv returned {len(papers)} papers for: {config.ARXIV_QUERY}")
    papers = download_and_parse(papers)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with config.PAPERS_FILE.open("w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"saved {len(papers)} papers to {config.PAPERS_FILE}")
    return papers


def load_papers() -> list[dict]:
    with config.PAPERS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
