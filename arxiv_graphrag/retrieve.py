"""Hybrid retrieval: dense + BM25 + knowledge-graph expansion, fused with RRF, then reranked.

Retrieval modes (used by the evaluation to measure what each stage adds):
    dense         FAISS over BGE embeddings
    bm25          keyword search
    hybrid        dense + BM25, reciprocal rank fusion
    hybrid_graph  hybrid + chunks from papers linked through the knowledge graph
    full          hybrid_graph + cross-encoder reranking (default)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

from . import config
from .graph import Graph
from .index import Index

MODES = ("dense", "bm25", "hybrid", "hybrid_graph", "full")


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda d: -scores[d])


def diversify(ranked: list[int], paper_of: dict[int, str], k: int, per_paper: int = 3) -> list[int]:
    out, counts = [], {}
    for i in ranked:
        p = paper_of[i]
        if counts.get(p, 0) < per_paper:
            out.append(i)
            counts[p] = counts.get(p, 0) + 1
        if len(out) == k:
            break
    return out


@dataclass
class Retrieval:
    query: str
    chunks: list[dict]
    linked_entities: list[str] = field(default_factory=list)
    linked_authors: list[str] = field(default_factory=list)
    papers: list[dict] = field(default_factory=list)  # cards for papers in the context
    related: list[dict] = field(default_factory=list)  # graph neighbours of those papers


class Retriever:
    def __init__(self, index: Index | None = None, graph: Graph | None = None):
        self.index = index or Index()
        self.graph = graph or Graph()
        self.paper_of = {i: c["paper_id"] for i, c in enumerate(self.index.chunks)}

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(config.RERANK_MODEL, device=config.QUERY_DEVICE, max_length=512)

    def _graph_candidates(self, query: str) -> tuple[list[int], list[str], list[str], list[str]]:
        entities = self.graph.link_entities(query)
        authors = self.graph.link_authors(query)
        papers = [p for p, _ in self.graph.papers_for_entities(entities, limit=8)]
        papers += [p for p in self.graph.papers_for_authors(authors) if p not in papers]
        ranked: list[int] = []
        for p in papers:
            idxs = self.index.by_paper.get(p, [])
            ranked += [i for i, _ in self.index.dense(query, 2, restrict=idxs)]
        return ranked, entities, authors, papers

    def search(self, query: str, mode: str = "full", k: int = config.TOP_K_CONTEXT) -> Retrieval:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        n = config.TOP_K_CANDIDATES
        dense = [i for i, _ in self.index.dense(query, n)] if mode != "bm25" else []
        keyword = [i for i, _ in self.index.keyword(query, n)] if mode != "dense" else []
        entities, authors, linked_papers = [], [], []

        if mode == "dense":
            ranked = dense
        elif mode == "bm25":
            ranked = keyword
        else:
            lists = [dense, keyword]
            if mode in ("hybrid_graph", "full"):
                graph_list, entities, authors, linked_papers = self._graph_candidates(query)
                lists.append(graph_list)
            ranked = rrf(lists)

        if mode == "full" and ranked:
            cands = ranked[:n]
            pairs = [(query, f"{self.index.chunks[i]['header']}\n{self.index.chunks[i]['text']}") for i in cands]
            scores = self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)
            ranked = [i for _, i in sorted(zip(scores, cands), key=lambda t: -t[0])]

        chosen = diversify(ranked, self.paper_of, k)
        # Make sure every paper the question names through the graph (e.g. both sides of a
        # comparison) is represented, replacing the lowest-ranked chunks if needed.
        present = {self.paper_of[i] for i in chosen}
        for p in linked_papers[:4]:
            if p not in present:
                best = next((i for i in ranked if self.paper_of[i] == p), None)
                if best is None and self.index.by_paper.get(p):
                    best = self.index.by_paper[p][0]
                if best is not None:
                    chosen = chosen[:-1] if len(chosen) >= k else chosen
                    chosen.append(best)
                    present.add(p)

        chunks = [dict(self.index.chunks[i], rank=r + 1) for r, i in enumerate(chosen)]
        paper_ids = list(dict.fromkeys(c["paper_id"] for c in chunks))
        cards = [self.graph.paper_card(p) for p in paper_ids]
        related = [
            dict(self.graph.paper_card(pid), shared=names[:6], shared_count=n_shared)
            for pid, n_shared, names in self.graph.related_papers(paper_ids[:3], limit=4)
        ]
        return Retrieval(query, chunks, entities, authors, cards, related)
