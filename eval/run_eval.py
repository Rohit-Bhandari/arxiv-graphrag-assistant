"""Evaluate retrieval for every mode, and answer quality for the full pipeline.

Retrieval (all questions, all modes), paper-level unless noted:
    Hit@1, Hit@k   gold paper is the top result / within the k context chunks
    MRR            1 / rank of the first chunk from the gold paper
    Chunk recall   the exact gold chunk is in the context
    Latency        median retrieval time

Answers (first --answers questions, "full" vs "dense" mode): an LLM judge scores
    correctness   does the answer contain the reference answer's information (0/1)
    faithfulness  is every claim supported by the cited sources (0/1)
and we count the share of answers that cite at least one source.

    python eval/run_eval.py --answers 30
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arxiv_graphrag import config  # noqa: E402
from arxiv_graphrag.answer import Assistant  # noqa: E402
from arxiv_graphrag.llm import chat_json  # noqa: E402
from arxiv_graphrag.retrieve import MODES, Retriever  # noqa: E402

HERE = Path(__file__).parent

JUDGE = """You are grading a question-answering system over research papers.

Question: {question}
Reference answer (from the paper): {reference}

System answer:
{answer}

Sources the system cited:
{cited}

Return JSON with two fields, each 0 or 1:
- "correct": 1 if the system answer contains the key information of the reference answer (wording may differ), else 0.
- "faithful": 1 if every factual claim in the system answer is supported by the cited sources, else 0. An answer that says the information is missing and makes no claims counts as faithful.
JSON only."""


def retrieval_eval(retriever: Retriever, questions: list[dict]) -> dict:
    out = {}
    for mode in MODES:
        hits1 = hitsk = rr = chunk_hits = 0
        times = []
        for q in questions:
            t = time.perf_counter()
            r = retriever.search(q["question"], mode=mode)
            times.append(time.perf_counter() - t)
            papers = [c["paper_id"] for c in r.chunks]
            if papers and papers[0] == q["gold_paper"]:
                hits1 += 1
            if q["gold_paper"] in papers:
                hitsk += 1
                rr += 1 / (papers.index(q["gold_paper"]) + 1)
            if q["gold_chunk"] in {c["id"] for c in r.chunks}:
                chunk_hits += 1
        n = len(questions)
        out[mode] = {
            "hit@1": hits1 / n,
            f"hit@{config.TOP_K_CONTEXT}": hitsk / n,
            "mrr": rr / n,
            "chunk_recall": chunk_hits / n,
            "median_latency_s": statistics.median(times),
        }
        print(mode, out[mode])
    return out


def answer_eval(assistant: Assistant, questions: list[dict], modes=("full", "dense")) -> tuple[dict, list[dict]]:
    summary, records = {}, []
    for mode in modes:
        correct = faithful = cited_any = 0
        gen_times = []
        for q in questions:
            ans = assistant.ask(q["question"], mode=mode, log=False)
            cited = ans.cited_sources()
            cited_any += bool(cited)
            cited_text = "\n\n".join(f"[S{s['n']}] {s['text']}" for s in cited) or "(none)"
            verdict = chat_json(
                [{"role": "user", "content": JUDGE.format(question=q["question"], reference=q["reference_answer"], answer=ans.text, cited=cited_text)}],
                max_tokens=100,
            )
            c, f = int(verdict.get("correct", 0)), int(verdict.get("faithful", 0))
            correct += c
            faithful += f
            gen_times.append(ans.timings["total_s"])
            records.append({"mode": mode, "id": q["id"], "question": q["question"], "answer": ans.text, "correct": c, "faithful": f})
            print(mode, q["id"], c, f)
        n = len(questions)
        summary[mode] = {
            "correct": correct / n,
            "faithful": faithful / n,
            "cites_sources": cited_any / n,
            "median_total_latency_s": statistics.median(gen_times),
        }
    return summary, records


def to_markdown(ret: dict, ans: dict | None, n_q: int, n_a: int) -> str:
    k = config.TOP_K_CONTEXT
    lines = [
        f"## Retrieval ({n_q} questions)",
        "",
        f"| Mode | Hit@1 | Hit@{k} | MRR | Gold-chunk recall@{k} | Median latency (s) |",
        "|---|---|---|---|---|---|",
    ]
    for mode, m in ret.items():
        lines.append(f"| {mode} | {m['hit@1']:.2f} | {m[f'hit@{k}']:.2f} | {m['mrr']:.2f} | {m['chunk_recall']:.2f} | {m['median_latency_s']:.2f} |")
    if ans:
        lines += [
            "",
            f"## Answers ({n_a} questions, judged by {config.LLM_MODEL})",
            "",
            "| Mode | Correct | Faithful to cited sources | Cites sources | Median end-to-end latency (s) |",
            "|---|---|---|---|---|",
        ]
        for mode, m in ans.items():
            lines.append(f"| {mode} | {m['correct']:.2f} | {m['faithful']:.2f} | {m['cites_sources']:.2f} | {m['median_total_latency_s']:.1f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    ap.add_argument("--answers", type=int, default=30, help="questions to use for answer evaluation (0 to skip)")
    args = ap.parse_args()
    questions = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines()]
    assistant = Assistant()
    ret = retrieval_eval(assistant.retriever, questions)
    ans, records = (None, [])
    if args.answers:
        ans, records = answer_eval(assistant, questions[: args.answers])
    (HERE / "results.json").write_text(json.dumps({"retrieval": ret, "answers": ans, "answer_records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(ret, ans, len(questions), min(args.answers, len(questions)))
    (HERE / "results.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
