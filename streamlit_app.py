"""
Streamlit web UI for Document Intelligence Agent.
Upload a PDF contract → extract clauses → risk analysis → Q&A.
"""

import streamlit as st
import os
import tempfile

from extractor import extract_pdf_bytes, segment_into_clauses, make_collection_name
from risk_analyzer import analyze_document, summarize_risk_profile, detect_keyword_risks
from retriever import store_clauses, retrieve, answer_question, list_collections


# ── LLM Config ────────────────────────────────────────────────────────────────

def get_model():
    import os
    groq_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")
    if groq_key:
        from langchain_groq import ChatGroq
        return ChatGroq(model="llama-3.3-70b-versatile", api_key=groq_key)
    from langchain_ollama import ChatOllama
    base = os.getenv("OLLAMA_BASE_URL") or st.secrets.get("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(model="qwen3.5:9b", base_url=base, temperature=0.1)


# ── Streamlit UI ─────────────────────────────────────────────────────────────

st.set_page_config(page_title="Document Intelligence Agent", page_icon="📄")
st.title("📄 Document Intelligence Agent")
st.markdown(
    "Upload a contract or legal PDF. The agent extracts clauses, "
    "flags risky language, and answers questions about the document."
)

# ── Session state ─────────────────────────────────────────────────────────────

if "clauses" not in st.session_state:
    st.session_state.clauses = []
if "risks" not in st.session_state:
    st.session_state.risks = []
if "collection_name" not in st.session_state:
    st.session_state.collection_name = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "risk_summary" not in st.session_state:
    st.session_state.risk_summary = None

# ── Sidebar: Upload ──────────────────────────────────────────────────────────

st.sidebar.title("📤 Upload Document")

uploaded_file = st.sidebar.file_uploader(
    "Upload a PDF contract",
    type=["pdf"],
    help="Upload a PDF. It will be analyzed for clauses and risk.",
)

if uploaded_file and st.session_state.doc_name != uploaded_file.name:
    with st.sidebar.status("Processing..."):
        st.sidebar.write(f"File: **{uploaded_file.name}**")

        # 1. Extract text
        with st.spinner("Extracting text..."):
            text = extract_pdf_bytes(uploaded_file.read())
        st.sidebar.success(f"Extracted {len(text)} chars")

        # 2. Segment into clauses
        with st.spinner("Segmenting into clauses..."):
            clauses = segment_into_clauses(text)
        st.sidebar.success(f"Found {len(clauses)} clauses")

        # 3. Analyze risk
        with st.spinner("Analyzing risk..."):
            risks = analyze_document(clauses)
        st.sidebar.success("Risk analysis complete")

        # 4. Store in ChromaDB
        coll_name = make_collection_name(uploaded_file.name)
        with st.spinner("Indexing for Q&A..."):
            risk_dict = {r.clause_id: r for r in risks}
            n_stored = store_clauses(coll_name, clauses, risk_assignments=risk_dict)
        st.sidebar.success(f"Indexed {n_stored} clauses")

        # Save to session
        st.session_state.clauses = clauses
        st.session_state.risks = risks
        st.session_state.collection_name = coll_name
        st.session_state.doc_name = uploaded_file.name
        st.session_state.risk_summary = summarize_risk_profile(risks)
        st.session_state.chat_history = []
        st.rerun()

# Show current doc
if st.session_state.doc_name:
    st.sidebar.success(f"📄 {st.session_state.doc_name}")

    # Risk summary
    summary = st.session_state.risk_summary
    if summary:
        st.sidebar.markdown("---")
        st.sidebar.markdown("#### Risk Summary")
        cols = st.sidebar.columns(3)
        cols[0].metric("🔴 High", summary["high_risk"])
        cols[1].metric("🟡 Medium", summary["medium_risk"])
        cols[2].metric("🟢 Low", summary["low_risk"])

        if summary["flagged_categories"]:
            st.sidebar.markdown("**Flagged categories:**")
            for cat in summary["flagged_categories"]:
                st.sidebar.markdown(f"  - {cat}")

# Show collections
st.sidebar.markdown("---")
st.sidebar.caption("**Stored documents:**")
for coll in list_collections():
    st.sidebar.text(f"  📄 {coll['name']} ({coll['count']} clauses)")

# ── Main: Clause Table ────────────────────────────────────────────────────────

if st.session_state.clauses:
    st.markdown("---")
    st.markdown("## 📋 Clause Analysis")

    # Tabs: All | High Risk | Q&A
    tab_all, tab_high, tab_qa = st.tabs(["All Clauses", "🚨 High Risk Only", "❓ Q&A"])

    with tab_all:
        for risk in st.session_state.risks:
            clause = st.session_state.clauses[next(
                (i for i, c in enumerate(st.session_state.clauses) if c.id == risk.clause_id), 0
            )]
            icon = {1: "🚨", 2: "⚠️", 3: "✅"}[risk.risk_level]
            color = {1: "red", 2: "yellow", 3: "green"}[risk.risk_level]
            with st.expander(f"{icon} [{risk.clause_id}] {clause.type} — {risk.risk_label}", expanded=(risk.risk_level == 1)):
                st.markdown(f"**Clause:** {clause.text[:500]}{'...' if len(clause.text) > 500 else ''}")
                st.markdown(f"**Summary:** {clause.summary}")
                st.markdown(f"**Why it's risky:** {risk.explanation}")
                if risk.flags:
                    st.markdown(f"**Flagged terms:** `{'`, `'.join(risk.flags)}`")
                st.markdown(f"**Recommendation:** {risk.recommendation}")

    with tab_high:
        high_risks = [r for r in st.session_state.risks if r.risk_level == 1]
        if not high_risks:
            st.success("No high-risk clauses found. ✅")
        for risk in high_risks:
            clause = st.session_state.clauses[next(
                (i for i, c in enumerate(st.session_state.clauses) if c.id == risk.clause_id), 0
            )]
            with st.expander(f"🚨 [{risk.clause_id}] {risk.risk_category}"):
                st.markdown(f"> {clause.text[:600]}{'...' if len(clause.text) > 600 else ''}")
                st.markdown(f"**Explanation:** {risk.explanation}")
                st.markdown(f"**Recommendation:** {risk.recommendation}")
                if risk.flags:
                    st.markdown(f"**Flagged:** `{'`, `'.join(risk.flags)}`")

    with tab_qa:
        st.markdown("Ask questions about this document:")
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if question := st.chat_input("Ask about the contract..."):
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching clauses..."):
                    results = retrieve(question, st.session_state.collection_name, n_results=5)
                    answer = answer_question(question, st.session_state.collection_name, results)

                st.markdown(answer)

                # Show relevant clauses
                if results:
                    with st.expander(f"📄 {len(results)} relevant clause(s) found"):
                        for r in results:
                            risk_tag = f"[{r.risk_category}, level {r.risk_level}]" if r.risk_level else ""
                            st.markdown(f"**{r.type}** {risk_tag}")
                            st.markdown(f"{r.text[:300]}{'...' if len(r.text) > 300 else ''}")
                            st.markdown(f"_Relevance: {r.score:.0%}_")
                            st.markdown("---")

            st.session_state.chat_history.append({"role": "assistant", "content": answer})

elif not uploaded_file:
    st.info("👈 Upload a PDF contract in the sidebar to get started.")
