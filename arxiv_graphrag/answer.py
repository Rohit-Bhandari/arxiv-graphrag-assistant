"""Answer questions with citations, using retrieved chunks plus knowledge-graph facts."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from . import config
from .llm import chat
from .retrieve import Retrieval, Retriever

SYSTEM = """You are a research assistant for computer-vision papers accepted to CVPR and posted on arXiv.
Answer the question using only the sources and graph facts provided.
- Cite every claim with source tags like [S1] or [S2][S4]. Cite graph facts with the source tag of that paper.
- When comparing papers, cover each paper the question names, then state the key differences.
- If the sources do not contain the answer, say what is missing instead of guessing.
- Be concise: at most about 200 words unless the question asks for detail."""


@dataclass
class Answer:
    question: str
    text: str
    sources: list[dict]
    related: list[dict]
    linked_entities: list[str]
    timings: dict = field(default_factory=dict)

    def cited_sources(self) -> list[dict]:
        tags = set(re.findall(r"\[S(\d+)\]", self.text))
        return [s for s in self.sources if str(s["n"]) in tags]


def build_prompt(r: Retrieval) -> tuple[str, list[dict]]:
    tag = {}
    sources = []
    for c in r.chunks:
        n = len(sources) + 1
        card = next(p for p in r.papers if p["id"] == c["paper_id"])
        tag.setdefault(c["paper_id"], n)
        sources.append({"n": n, "paper_id": c["paper_id"], "title": card["title"], "url": card["url"], "section": c["section"], "text": c["text"]})
    parts = ["Sources:"]
    for s in sources:
        parts.append(f"[S{s['n']}] arXiv:{s['paper_id']} \"{s['title']}\" (section: {s['section']})\n{s['text']}")
    parts.append("\nKnowledge-graph facts about these papers:")
    for p in r.papers:
        ents = "; ".join(f"{t}s: {', '.join(v)}" for t, v in p["entities"].items())
        method = f"proposes {p['proposed_method']}; " if p["proposed_method"] else ""
        parts.append(f"- [S{tag[p['id']]}] arXiv:{p['id']}: {method}{ents}. Authors: {', '.join(p['authors'][:6])}.")
    if r.related:
        parts.append("\nRelated papers in the corpus (share entities with the papers above; no full text provided):")
        for p in r.related:
            parts.append(f"- arXiv:{p['id']} \"{p['title']}\" shares: {', '.join(p['shared'])}")
    return "\n\n".join(parts), sources


class Assistant:
    def __init__(self, retriever: Retriever | None = None):
        self.retriever = retriever or Retriever()

    def ask(self, question: str, mode: str = "full", log: bool = True) -> Answer:
        t0 = time.perf_counter()
        r = self.retriever.search(question, mode=mode)
        t1 = time.perf_counter()
        context, sources = build_prompt(r)
        text = chat(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{context}\n\nQuestion: {question}"}],
            max_tokens=700,
        )
        t2 = time.perf_counter()
        ans = Answer(
            question,
            text,
            sources,
            r.related,
            r.linked_entities,
            {"retrieval_s": round(t1 - t0, 3), "generation_s": round(t2 - t1, 3), "total_s": round(t2 - t0, 3)},
        )
        if log:
            self._log(ans, mode)
        return ans

    @staticmethod
    def _log(ans: Answer, mode: str) -> None:
        config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "question": ans.question,
            "answer": ans.text,
            "sources": [{"n": s["n"], "paper_id": s["paper_id"], "section": s["section"]} for s in ans.sources],
            "cited": [s["n"] for s in ans.cited_sources()],
            "linked_entities": ans.linked_entities,
            "timings": ans.timings,
        }
        with config.LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def to_dict(ans: Answer) -> dict:
    return asdict(ans)
