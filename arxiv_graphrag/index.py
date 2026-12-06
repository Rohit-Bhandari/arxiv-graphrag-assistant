"""Dense (FAISS) and keyword (BM25) indexes over paper chunks."""

from __future__ import annotations

import json
import re
from functools import cached_property

import faiss
import numpy as np

from . import config

# BGE models expect this instruction in front of queries (not passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_STOP = set(
    "a an and are as at be by for from has have how in is it its of on or that the this to was were what which who why with "
    "does do did paper papers about between compare their they them can use used using".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _passage(chunk: dict) -> str:
    return f"{chunk['header']}\n{chunk['text']}"


def build(chunks: list[dict], device: str | None = None) -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.EMBED_MODEL, device=device)
    vecs = model.encode(
        [_passage(c) for c in chunks], batch_size=64, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True
    ).astype("float32")
    index = faiss.IndexFlatIP(vecs.shape[1])  # exact search; ~10k chunks need nothing fancier
    index.add(vecs)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.INDEX_DIR / "chunks.faiss"))
    with config.CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


class Index:
    def __init__(self):
        with config.CHUNKS_FILE.open(encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.faiss = faiss.read_index(str(config.INDEX_DIR / "chunks.faiss"))
        self.by_paper: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            self.by_paper.setdefault(c["paper_id"], []).append(i)

    @cached_property
    def embedder(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(config.EMBED_MODEL, device=config.QUERY_DEVICE)

    @cached_property
    def bm25(self):
        from rank_bm25 import BM25Okapi

        return BM25Okapi([tokenize(_passage(c)) for c in self.chunks])

    def dense(self, query: str, k: int, restrict: list[int] | None = None) -> list[tuple[int, float]]:
        q = self.embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        if restrict is not None:
            sub = np.array(restrict)
            vecs = np.vstack([self.faiss.reconstruct(int(i)) for i in sub])
            scores = vecs @ q[0]
            order = np.argsort(-scores)[:k]
            return [(int(sub[j]), float(scores[j])) for j in order]
        scores, ids = self.faiss.search(q, k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def keyword(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
