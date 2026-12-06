"""Streamlit chat interface.  Run:  streamlit run app.py"""

from __future__ import annotations

import streamlit as st

from arxiv_graphrag import config
from arxiv_graphrag.answer import Assistant
from arxiv_graphrag.llm import LLMError

st.set_page_config(page_title="arXiv GraphRAG Assistant", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading indexes and knowledge graph…")
def assistant() -> Assistant:
    return Assistant()


bot = assistant()
graph = bot.retriever.graph

with st.sidebar:
    st.header("Corpus")
    s = graph.stats()
    st.metric("CVPR papers", s["papers"])
    c1, c2 = st.columns(2)
    c1.metric("Entities", s["entities"])
    c2.metric("Graph edges", s["edges"])
    st.caption(f"LLM: `{config.LLM_MODEL}` via Ollama · embeddings: `{config.EMBED_MODEL}` · reranker: `{config.RERANK_MODEL}`")
    mode = st.selectbox(
        "Retrieval mode",
        ["full", "hybrid_graph", "hybrid", "dense", "bm25"],
        help="full = dense + BM25 + knowledge graph, fused with RRF, then cross-encoder reranking",
    )
    st.subheader("Most common in the corpus")
    for t in ("task", "dataset", "method"):
        st.caption(f"**{t.title()}s:** " + ", ".join(n for n, _ in graph.top_entities(t, 6)))
    st.subheader("Try")
    examples = [
        "Which papers work on 3D Gaussian splatting, and what problems do they address?",
        "What datasets are most often used for evaluation, and by which papers?",
        "Compare how two papers use diffusion models.",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex

st.title("📚 arXiv GraphRAG Assistant")
st.caption("Ask about recent CVPR papers on arXiv. Answers cite their sources; related papers come from the knowledge graph.")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["q"])
    with st.chat_message("assistant"):
        st.markdown(turn["a"])

question = st.chat_input("Ask about the papers…") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving and generating…"):
                ans = bot.ask(question, mode=mode)
        except LLMError as exc:
            st.error(str(exc))
            st.stop()
        st.markdown(ans.text)
        t = ans.timings
        st.caption(f"Retrieval {t['retrieval_s']:.2f}s · generation {t['generation_s']:.1f}s · linked entities: {', '.join(e.split(':', 1)[1] for e in ans.linked_entities) or 'none'}")
        with st.expander(f"Sources ({len(ans.sources)})", expanded=True):
            for s in ans.sources:
                st.markdown(f"**[S{s['n']}]** [{s['title']}]({s['url']}) · *{s['section']}*")
                st.caption(s["text"][:400] + ("…" if len(s["text"]) > 400 else ""))
        if ans.related:
            with st.expander("Related papers from the knowledge graph"):
                for p in ans.related:
                    st.markdown(f"- [{p['title']}]({p['url']}): shares {', '.join(p['shared'])}")
    st.session_state.history.append({"q": question, "a": ans.text})
