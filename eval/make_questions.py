"""Generate a held-out question set for retrieval evaluation.

For a random sample of papers, one body chunk (not the abstract) is picked and the LLM
writes a question that the chunk answers. The question's gold labels are that paper
and that chunk. Questions are asked to avoid quoting the chunk and to not name the
paper, so retrieval cannot succeed by copying rare phrases.

    python eval/make_questions.py --n 60
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arxiv_graphrag import config  # noqa: E402
from arxiv_graphrag.llm import chat_json  # noqa: E402

PROMPT = """Here is a passage from a computer-vision research paper titled "{title}".

Passage ({section}):
{text}

Write one question that a researcher could ask and that this passage answers.
Rules:
- Do not mention the paper title. You may mention the method name only if the question would be ambiguous without it.
- Do not copy phrases of more than three words from the passage.
- The question must be specific (not "what is this paper about").
Return JSON: {{"question": "...", "answer": "a one or two sentence answer taken from the passage"}}"""

SKIP_SECTIONS = ("front matter", "abstract", "acknowledg", "appendix", "supplementary")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(Path(__file__).parent / "questions.jsonl"))
    args = ap.parse_args()

    chunks = [json.loads(l) for l in config.CHUNKS_FILE.read_text(encoding="utf-8").splitlines()]
    papers = {json.loads(l)["id"]: json.loads(l) for l in config.PAPERS_FILE.read_text(encoding="utf-8").splitlines()}
    by_paper: dict[str, list[dict]] = {}
    for c in chunks:
        if not c["section"].lower().startswith(SKIP_SECTIONS) and len(c["text"].split()) > 150:
            by_paper.setdefault(c["paper_id"], []).append(c)

    rng = random.Random(args.seed)
    sample = rng.sample(sorted(by_paper), min(args.n, len(by_paper)))
    with open(args.out, "w", encoding="utf-8") as f:
        for i, pid in enumerate(sample):
            chunk = rng.choice(by_paper[pid])
            data = chat_json(
                [{"role": "user", "content": PROMPT.format(title=papers[pid]["title"], section=chunk["section"], text=chunk["text"])}],
                temperature=0.3,
                max_tokens=300,
            )
            rec = {
                "id": f"q{i:03d}",
                "question": data["question"].strip(),
                "reference_answer": data.get("answer", "").strip(),
                "gold_paper": pid,
                "gold_chunk": chunk["id"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(rec["id"], rec["question"])


if __name__ == "__main__":
    main()
