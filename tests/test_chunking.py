from arxiv_graphrag.chunking import chunk_paper, split_sections, window

MD = """# A Great Paper

**Abstract**
We do things that matter a lot for many reasons and here is why it matters to everyone reading this.

## 1 Introduction
""" + "intro words " * 40 + """
**3. Method**
""" + "method words " * 200 + """
## References
[1] Someone. Something. 2020.
"""

PAPER = {"id": "2501.00001", "title": "A Great Paper", "abstract": "We propose X."}


def test_sections_stop_at_references_and_detect_bold_headings():
    titles = [t for t, _ in split_sections(MD)]
    assert "1 Introduction" in titles
    assert "3. Method" in titles
    assert not any("Reference" in t for t in titles)


def test_window_overlap_and_coverage():
    words = list(range(10))
    spans = window(words, 4, 1)
    assert spans[0] == [0, 1, 2, 3] and spans[1][0] == 3
    assert spans[-1][-1] == 9


def test_chunks_start_with_abstract_and_carry_headers():
    chunks = chunk_paper(PAPER, MD, size=120, overlap=20)
    assert chunks[0]["section"] == "Abstract" and chunks[0]["text"] == "We propose X."
    assert all(c["header"].startswith("A Great Paper |") for c in chunks)
    assert len({c["id"] for c in chunks}) == len(chunks)
    method = [c for c in chunks if c["section"] == "3. Method"]
    assert len(method) >= 3  # 400 words in 120-word windows


def test_headings_with_each_word_bolded():
    from arxiv_graphrag.chunking import split_sections

    body = " ".join(["word"] * 30)
    md = f"**1** **Introduction**\n{body}\n**3.1** **Concept** **Generation**\n{body}\n**References**\n[1] x"
    assert [t for t, _ in split_sections(md)] == ["1 Introduction", "3.1 Concept Generation"]
