"""Command-line entry point.

    python -m arxiv_graphrag ingest      # fetch CVPR papers from arXiv, PDFs -> Markdown
    python -m arxiv_graphrag build       # extract entities, build the knowledge graph and indexes
    python -m arxiv_graphrag ask "Which papers use diffusion models for video editing?"
    python -m arxiv_graphrag stats
"""

from __future__ import annotations

import argparse
import sys

from . import config


def cmd_ingest(_args) -> None:
    from . import ingest

    ingest.run()


def cmd_build(args) -> None:
    from . import extract, graph, index
    from .chunking import chunk_paper
    from .ingest import load_papers

    papers = load_papers()
    if not args.skip_extract:
        extractions = extract.run(papers)
    else:
        import json

        extractions = [json.loads(l) for l in config.ENTITIES_FILE.read_text(encoding="utf-8").splitlines()]
    print(f"entities extracted for {len(extractions)}/{len(papers)} papers")
    graph.build(papers, extractions)
    chunks = []
    for p in papers:
        md = (config.MARKDOWN_DIR / f"{p['id']}.md").read_text(encoding="utf-8")
        chunks += chunk_paper(p, md, config.CHUNK_WORDS, config.CHUNK_OVERLAP_WORDS)
    print(f"{len(chunks)} chunks from {len(papers)} papers")
    index.build(chunks, device=args.device)
    from .graph import Graph

    print(Graph().stats())


def cmd_ask(args) -> None:
    from .answer import Assistant

    ans = Assistant().ask(args.question, mode=args.mode)
    print(ans.text, "\n")
    for s in ans.sources:
        print(f"[S{s['n']}] {s['title']} ({s['section']}) {s['url']}")
    if ans.related:
        print("\nRelated papers (knowledge graph):")
        for p in ans.related:
            print(f"- {p['title']} {p['url']} (shares: {', '.join(p['shared'])})")
    print(f"\n{ans.timings}", file=sys.stderr)


def cmd_stats(_args) -> None:
    from .graph import Graph

    g = Graph()
    print(g.stats())
    for t in ("task", "dataset", "method", "metric"):
        print(f"top {t}s:", ", ".join(f"{n} ({c})" for n, c in g.top_entities(t, 8)))


def main() -> None:
    ap = argparse.ArgumentParser(prog="arxiv_graphrag", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest").set_defaults(fn=cmd_ingest)
    b = sub.add_parser("build")
    b.add_argument("--skip-extract", action="store_true", help="reuse data/entities.jsonl")
    b.add_argument("--device", default=None, help="device for embedding chunks (default: GPU if available)")
    b.set_defaults(fn=cmd_build)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--mode", default="full", choices=["dense", "bm25", "hybrid", "hybrid_graph", "full"])
    a.set_defaults(fn=cmd_ask)
    sub.add_parser("stats").set_defaults(fn=cmd_stats)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
