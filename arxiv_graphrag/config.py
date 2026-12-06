"""Paths, model names and tunables. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("GRAPHRAG_DATA_DIR", ROOT / "data"))
PDF_DIR = DATA_DIR / "pdfs"
MARKDOWN_DIR = DATA_DIR / "markdown"
PAPERS_FILE = DATA_DIR / "papers.jsonl"
ENTITIES_FILE = DATA_DIR / "entities.jsonl"
CHUNKS_FILE = DATA_DIR / "chunks.jsonl"
INDEX_DIR = DATA_DIR / "index"
GRAPH_DIR = DATA_DIR / "graph.kuzu"
LOG_FILE = Path(os.getenv("GRAPHRAG_LOG_FILE", ROOT / "logs" / "interactions.jsonl"))

# arXiv: computer-vision papers whose comments mention CVPR (e.g. "Accepted to CVPR 2026").
ARXIV_QUERY = os.getenv("GRAPHRAG_ARXIV_QUERY", "cat:cs.CV AND co:CVPR")
MAX_PAPERS = int(os.getenv("GRAPHRAG_MAX_PAPERS", "100"))
PDF_LAYOUT = os.getenv("GRAPHRAG_PDF_LAYOUT", "0") == "1"  # use the (slow) layout model for PDF parsing

# Local LLM served by Ollama (https://ollama.com).
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("GRAPHRAG_LLM", "qwen3.5:9b")

EMBED_MODEL = os.getenv("GRAPHRAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("GRAPHRAG_RERANK_MODEL", "BAAI/bge-reranker-base")
# Keep the GPU for the LLM at query time; embedding a query and reranking ~30 chunks is fast on CPU.
QUERY_DEVICE = os.getenv("GRAPHRAG_QUERY_DEVICE", "cpu")

CHUNK_WORDS = int(os.getenv("GRAPHRAG_CHUNK_WORDS", "300"))
CHUNK_OVERLAP_WORDS = int(os.getenv("GRAPHRAG_CHUNK_OVERLAP", "50"))
TOP_K_CANDIDATES = 30  # per retriever, before fusion
TOP_K_CONTEXT = 6  # chunks passed to the LLM
