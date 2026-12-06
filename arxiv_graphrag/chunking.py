"""Section-aware chunking of paper Markdown.

Chunks never cross a section boundary, the references section is dropped, and each
chunk is prefixed with the paper title and section name so it still makes sense when
retrieved on its own.
"""

from __future__ import annotations

import re

_HEADING = re.compile(r"^\s*#{1,6}\s+(.*)$")
# Bold-only lines are how pymupdf4llm often renders section titles, e.g. "**3. Method**".
_BOLD_HEADING = re.compile(
    r"^\s*\*\*((?:\d+(?:\.\d+)*\.?\s+[^*]{2,80})|(?:abstract|introduction|related work|conclusions?|references|"
    r"bibliography|acknowledg(?:e)?ments?|appendix|supplementary material))\*\*\s*$",
    re.I,
)
_REFERENCES = re.compile(r"^(\d+\.?\s*)?(references|bibliography|acknowledg(e)?ments?)\b", re.I)
_BOLD_GAP = re.compile(r"\*\*[ 	]+\*\*")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")


def _clean_heading(text: str) -> str:
    return re.sub(r"[*_`#]", "", text).strip()


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Return (section title, body) pairs, stopping at the references section."""
    sections: list[tuple[str, list[str]]] = [("Front matter", [])]
    for line in markdown.splitlines():
        # Some PDFs bold each word separately: "**1** **Introduction**" -> "**1 Introduction**"
        line = _BOLD_GAP.sub(" ", line)
        m = _HEADING.match(line) or _BOLD_HEADING.match(line)
        if m:
            title = _clean_heading(m.group(1))
            if _REFERENCES.match(title):
                break
            sections.append((title, []))
        else:
            sections[-1][1].append(line)
    out = []
    for title, lines in sections:
        body = _IMAGE.sub("", "\n".join(lines))
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
        if len(body.split()) >= 20:
            out.append((title, body))
    return out


def window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if len(words) <= size:
        return [words]
    step = max(size - overlap, 1)
    spans = []
    for start in range(0, len(words), step):
        spans.append(words[start : start + size])
        if start + size >= len(words):
            break
    return spans


def chunk_paper(paper: dict, markdown: str, size: int, overlap: int) -> list[dict]:
    # The arXiv abstract is the cleanest summary of a paper, so it is always chunk 0.
    chunks = [
        {
            "id": f"{paper['id']}#0",
            "paper_id": paper["id"],
            "section": "Abstract",
            "text": paper["abstract"],
            "header": f"{paper['title']} | Abstract",
        }
    ]
    for section, body in split_sections(markdown):
        if section.lower().startswith("abstract"):
            continue
        for piece in window(body.split(), size, overlap):
            n = len(chunks)
            chunks.append(
                {
                    "id": f"{paper['id']}#{n}",
                    "paper_id": paper["id"],
                    "section": section,
                    "text": " ".join(piece),
                    "header": f"{paper['title']} | {section}",
                }
            )
    return chunks
