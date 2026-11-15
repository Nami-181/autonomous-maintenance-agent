from pathlib import Path

import pandas as pd
import streamlit as st
from pypdf import PdfReader

from agent.config import MANUALS_DIR
from agent.domain import ALARMS
from agent.rag import get_index

st.title("Manuals")
st.caption("PDF service manuals and the maintenance policy, chunked by section with page provenance and indexed for "
           "hybrid retrieval (BM25 + dense embeddings). Drop in any PDF manual and it is indexed automatically.")

idx = get_index()
docs = sorted(MANUALS_DIR.glob("*.pdf"))
with st.container(horizontal=True):
    st.metric("Documents", len(docs), border=True, icon=":material/picture_as_pdf:")
    st.metric("Indexed chunks", len(idx.chunks), border=True, icon=":material/view_agenda:")
    st.metric("Alarm sections", len({c for ch in idx.chunks for c in ch.codes}), border=True, icon=":material/warning:")
    st.metric("Retrieval", "Hybrid" if "hybrid" in idx.mode else "BM25", border=True, icon=":material/join_inner:")
st.caption(f"Retrieval mode: {idx.mode}")

c1, c2 = st.columns([1.25, 1], gap="large")
with c1, st.container(border=True):
    st.markdown("**:material/search: Retrieval playground**")
    with st.form("rag"):
        q = st.text_input("Query", "vibration rising slowly, what should I check first?")
        a, b = st.columns(2)
        model = a.selectbox("Machine model filter", ["VMC-850", "HMC-500", "(none)"])
        code = b.selectbox("Alarm code", ["(none)", *ALARMS])
        go = st.form_submit_button("Search", icon=":material/search:", type="primary")
    if go or "rag_hits" not in st.session_state:
        st.session_state.rag_hits = idx.search(q, None if model == "(none)" else model,
                                               None if code == "(none)" else code, k=5)
    for i, h in enumerate(st.session_state.rag_hits, 1):
        with st.expander(f"{i}. {h['doc']} · p.{h['page']} · {h['section']}", expanded=i == 1):
            st.caption(f"`{h['chunk_id']}` · fused score {h['score']} · model {h['model'] or 'all'} · "
                       f"codes {', '.join(h['codes']) or '–'}")
            st.markdown(h["text"])

with c2, st.container(border=True):
    st.markdown("**:material/description: Library**")
    rows = []
    for p in docs:
        try:
            n = len(PdfReader(str(p)).pages)
        except Exception:
            n = None
        rows.append({"Document": p.name, "Pages": n, "Chunks": sum(1 for c in idx.chunks if c.doc == p.name),
                     "Model": next((c.model for c in idx.chunks if c.doc == p.name), None) or "all"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Indexed documents")
    pick = st.selectbox("Preview", [p.name for p in docs])
    if pick:
        st.pdf(str(MANUALS_DIR / pick), height=460, alt=f"Preview of {pick}")
    up = st.file_uploader("Add a PDF manual", type=["pdf"],
                          help="e.g. a publicly available machine manual. Name it with the model (VMC-850 / HMC-500) "
                               "to enable model filtering.")
    if up is not None and st.button("Index this manual", icon=":material/library_add:"):
        (MANUALS_DIR / Path(up.name).name).write_bytes(up.getvalue())
        with st.spinner("Re-indexing..."):
            get_index()
        st.toast("Manual indexed", icon=":material/task_alt:")
        st.rerun()
