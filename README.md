# arXiv GraphRAG Assistant

A question-answering assistant over recent CVPR papers on arXiv. It combines dense retrieval, BM25
and a knowledge graph of papers, authors, methods, datasets, tasks and metrics, reranks the
candidates with a cross-encoder, and answers with a local LLM (Ollama) that cites its sources. A
small evaluation measures what each retrieval stage adds.

## What it does

- Answers questions such as *"Which papers evaluate on KITTI, and what do they propose?"* or
  *"Compare how two papers use diffusion models"*, citing every claim as `[S1]`, `[S2]` with links
  to the paper.
- Suggests related papers through the knowledge graph: papers that share methods, datasets or tasks.
- Runs fully locally on one 8 GB laptop GPU, with no API keys.
- Logs every interaction (question, retrieved chunks, timings, answer) to `logs/interactions.jsonl`.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        A[arXiv API<br/>cat:cs.CV AND co:CVPR] --> B[PDFs]
        B -->|pymupdf4llm| C[Markdown]
        C --> D[Section-aware chunks<br/>300 words, 50 overlap]
        C -->|LLM, JSON mode| E[Entities per paper<br/>method, tasks, datasets,<br/>metrics, baselines]
    end
    subgraph Indexes
        D --> F[FAISS<br/>bge-small-en-v1.5]
        D --> G[BM25]
        E --> H[(Kuzu graph<br/>Paper, Author, Entity)]
    end
    Q[Question] --> F & G
    Q -->|entity and author linking| H
    F & G & H --> R[Reciprocal rank fusion]
    R --> S[Cross-encoder rerank<br/>bge-reranker-base]
    S --> T[Top 6 chunks,<br/>at most 3 per paper]
    T --> L[Local LLM via Ollama<br/>qwen3.5:9b]
    H -->|paper cards,<br/>related papers| L
    L --> O[Cited answer]
```

**Ingestion** ([arxiv_graphrag/ingest.py](arxiv_graphrag/ingest.py)): uses the official arXiv API
(not HTML scraping) and pauses between requests as arXiv asks. It takes the 100 most recent `cs.CV`
papers whose comment mentions CVPR, downloads the PDFs and converts them to Markdown.

**Chunking** ([arxiv_graphrag/chunking.py](arxiv_graphrag/chunking.py)): splits each paper by
section, including PDFs whose headings come out as bold text, and stops at the references. The
abstract becomes chunk 0. Every chunk carries a `title | section` header so it is understandable
on its own.

**Knowledge graph** ([arxiv_graphrag/extract.py](arxiv_graphrag/extract.py),
[arxiv_graphrag/graph.py](arxiv_graphrag/graph.py)): the LLM reads each paper's title, abstract and
introduction and returns the proposed method, tasks, datasets, metrics and the methods it builds on
as JSON. Entity names are normalised so `ImageNet` and `imagenet` become one node. The graph is
stored in [Kuzu](https://kuzudb.com), an embedded Cypher database, so there is no server to run:

```
(:Author)-[:AUTHORED]->(:Paper)-[:PROPOSES]->(:Entity {type: method})
                       (:Paper)-[:MENTIONS]->(:Entity {type: task | dataset | metric | method})
```

**Retrieval** ([arxiv_graphrag/retrieve.py](arxiv_graphrag/retrieve.py)):
1. Dense search (FAISS, BGE embeddings) and BM25 each return 30 candidates.
2. Entities and authors named in the question are linked to graph nodes, and the best chunks of
   the linked papers form a third candidate list.
3. The three lists are fused with reciprocal rank fusion.
4. A cross-encoder reranks the fused candidates.
5. The top 6 chunks are kept, at most 3 per paper. Papers the question names through the graph,
   for example both sides of a comparison, are always represented.

**Answering** ([arxiv_graphrag/answer.py](arxiv_graphrag/answer.py)): the prompt holds the
numbered sources, graph facts for each paper (proposed method, datasets, tasks) and related
papers. The model must cite every claim and say what is missing rather than guess.

## Evaluation

Question set ([eval/make_questions.py](eval/make_questions.py)): for a random sample of papers, one
body chunk (not the abstract) is picked, and the LLM writes a question that the chunk answers,
without naming the paper or copying long phrases. The gold labels are that paper and that chunk.

Retrieval is measured for each mode, adding one stage at a time. The answers of the full pipeline
and of plain dense RAG are graded by an LLM judge for correctness against the reference answer
and for faithfulness to the cited sources ([eval/run_eval.py](eval/run_eval.py)).

Results on 100 papers (2,453 chunks), 40 questions, RTX 4060 Laptop GPU:

| Retrieval mode | Hit@1 | Hit@6 | MRR | Gold-chunk recall@6 | Median latency |
|---|---|---|---|---|---|
| dense (FAISS) | 0.88 | 0.90 | 0.88 | 0.57 | 0.05 s |
| BM25 | 0.97 | 1.00 | 0.99 | 0.90 | 0.03 s |
| hybrid (dense + BM25, RRF) | 0.90 | 1.00 | 0.93 | 0.75 | 0.05 s |
| hybrid + graph | 0.90 | 0.97 | 0.92 | 0.72 | 0.07 s |
| **full** (hybrid + graph + reranker) | **1.00** | **1.00** | **1.00** | **0.93** | 6.2 s (CPU reranker) |

| Answers (15 questions, judged by qwen3.5:9b) | Correct | Faithful to cited sources | Cites sources | Median end-to-end latency |
|---|---|---|---|---|
| **full** pipeline | **1.00** | 1.00 | 1.00 | 12.6 s |
| plain dense RAG | 0.80 | 1.00 | 1.00 | 7.2 s |

What the numbers say:

- The cross-encoder reranker is the stage that matters most: it lifts gold-chunk recall from
  0.72–0.75 to 0.93 and is the only mode that ranks the gold paper first for every question.
- BM25 alone beats dense retrieval on this set. The questions are generated from a single chunk
  and still share technical terms with it, which suits keyword search; dense retrieval is weakest
  on rare names (model and dataset names).
- Graph expansion does not improve these single-chunk questions (0.72 vs 0.75 recall). It is
  built for questions that name a method, dataset or author across papers, for example *"Which
  papers use CLIP, and what for?"*, where it brings in papers whose chunks do not match the
  question text, and for the related-papers suggestions. A benchmark of multi-paper questions
  would be the next step to measure that.
- Better retrieval turns into better answers: 15/15 correct answers vs 12/15 for dense RAG, all
  with citations.
- The reranker runs on the CPU so that the 8 GB GPU stays free for the LLM; running it on the GPU
  (`GRAPHRAG_QUERY_DEVICE=cuda`) is the obvious latency fix when memory allows.

Full results: [eval/results.md](eval/results.md), [eval/results.json](eval/results.json); questions: [eval/questions.jsonl](eval/questions.jsonl).

Caveats: the questions are generated from single chunks, so they favour retrieval that finds one
specific passage; multi-paper and comparison questions are not scored here. The judge is the same
local model that writes the answers, so treat the answer scores as indicative.

## Run it

Requirements: Python 3.10+, [Ollama](https://ollama.com) with a model pulled
(`ollama pull qwen3.5:9b`), and PyTorch for your platform.

```bash
pip install -r requirements.txt

python -m arxiv_graphrag ingest            # ~100 papers: arXiv metadata, PDFs, Markdown
python -m arxiv_graphrag build             # entities via the LLM, Kuzu graph, FAISS + BM25 indexes
python -m arxiv_graphrag stats
python -m arxiv_graphrag ask "Which papers evaluate on KITTI, and what do they propose?"
streamlit run app.py

python eval/make_questions.py --n 40
python eval/run_eval.py --answers 15
pytest
```

Every setting (query, number of papers, models, chunk size) can be overridden with an environment
variable; see [arxiv_graphrag/config.py](arxiv_graphrag/config.py).

## Design notes

- **Why hybrid retrieval**: dense embeddings handle paraphrased questions; BM25 handles exact
  names such as dataset and model names; the graph links names in the question to the papers that
  use them, even when the chunk text does not match the question well.
- **Why an embedded graph database**: Kuzu runs in-process from a single directory, which keeps the
  project reproducible on a laptop. The upstream Kuzu project was archived in October 2025;
  LadybugDB is a maintained fork with the same Cypher API.
- **GPU budget**: the LLM gets the GPU. Query embedding and reranking run on the CPU; reranking 30
  chunks of up to 512 tokens takes about 6 s there, which is most of the retrieval latency.
- **PDF parsing**: the default text mode takes about 3 s per paper. pymupdf's layout model
  (`GRAPHRAG_PDF_LAYOUT=1`) gives a slightly cleaner reading order but takes 1–3 minutes per paper
  on a laptop CPU.

## History

This repository began in November 2024 as a notebook prototype (a scraper, PDF text extraction and
a FAISS index) that was never finished. That code is still in the git history. The current version
replaces it with the full pipeline, the knowledge graph, the UI and the evaluation.
