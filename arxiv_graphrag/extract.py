"""Extract knowledge-graph entities from each paper with the local LLM.

For every paper the LLM reads the title, abstract and the start of the introduction,
and returns the proposed method, tasks, datasets, metrics and the methods it builds on.
Names are normalised so that "ImageNet" and "imagenet" become one graph node.
"""

from __future__ import annotations

import json
import re

from tqdm import tqdm

from . import config
from .chunking import split_sections
from .llm import LLMError, chat_json

ENTITY_TYPES = ("task", "dataset", "metric", "method")

PROMPT = """You are building a knowledge graph of computer-vision research papers.
Read the paper excerpt and return JSON with exactly these keys:
- "proposed_method": the name of the method or model this paper introduces (short name, or "" if none)
- "tasks": research tasks addressed, e.g. "semantic segmentation", "text-to-image generation"
- "datasets": datasets or benchmarks used, e.g. "COCO", "ImageNet"
- "metrics": evaluation metrics, e.g. "FID", "mIoU"
- "methods": existing methods, models or techniques the paper builds on or compares with, e.g. "diffusion models", "CLIP", "Vision Transformer"
- "summary": one sentence on what the paper contributes
Use canonical short names. Only include items stated in the excerpt. At most 6 items per list.

Title: {title}

Abstract: {abstract}

Introduction (excerpt): {intro}"""



def normalise(name: str) -> str:
    """Canonical key for an entity name: lower-case, no punctuation noise, no trailing plural 's'."""
    key = re.sub(r"\s*\([^)]*\)", "", name.strip().lower())  # "large language models (LLMs)"
    key = re.sub(r"[\s_\-]+", " ", key)
    key = re.sub(r"[^\w\s.+/]", "", key).strip()
    if len(key) > 4 and key.endswith("s") and not key.endswith("ss"):
        key = key[:-1]
    return key


def _intro(markdown: str, words: int = 500) -> str:
    for title, body in split_sections(markdown):
        if "introduction" in title.lower():
            return " ".join(body.split()[:words])
    return ""


def extract_paper(paper: dict, markdown: str) -> dict:
    prompt = PROMPT.format(title=paper["title"], abstract=paper["abstract"], intro=_intro(markdown))
    data = chat_json([{"role": "user", "content": prompt}], max_tokens=600)
    out = {"paper_id": paper["id"], "summary": str(data.get("summary", "")).strip(), "entities": []}
    seen = set()
    proposed = str(data.get("proposed_method", "")).strip()
    if proposed:
        out["proposed_method"] = proposed
    for etype, key in (("task", "tasks"), ("dataset", "datasets"), ("metric", "metrics"), ("method", "methods")):
        for name in data.get(key, [])[:6]:
            name = str(name).strip()
            norm = normalise(name)
            if not norm or (etype, norm) in seen or len(norm) > 60:
                continue
            seen.add((etype, norm))
            out["entities"].append({"type": etype, "name": name, "key": norm})
    return out


def run(papers: list[dict]) -> list[dict]:
    done = {}
    if config.ENTITIES_FILE.exists():  # resume an interrupted run
        for line in config.ENTITIES_FILE.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["paper_id"]] = rec
    with config.ENTITIES_FILE.open("a", encoding="utf-8") as f:
        for p in tqdm([p for p in papers if p["id"] not in done], desc="Extracting entities"):
            md = (config.MARKDOWN_DIR / f"{p['id']}.md").read_text(encoding="utf-8")
            try:
                rec = extract_paper(p, md)
            except (LLMError, json.JSONDecodeError) as exc:
                print(f"skipping {p['id']}: {exc}")
                continue
            done[p["id"]] = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return [done[p["id"]] for p in papers if p["id"] in done]
