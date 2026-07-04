"""
Phase 4 -- Chat UI (Streamlit)
================================
Streamlit chat interface for the BVRIT FAQ RAG chatbot using OpenRouter.

Usage:
    streamlit run app.py

Environment:
    OPENAI_API_KEY   -- required (OpenRouter key)
    OPENAI_BASE_URL  -- set to https://openrouter.ai/api/v1
"""

from __future__ import annotations

import os
import time

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from retrieve import (
    DEFAULT_PERSIST_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    load_store,
    list_sections,
)
from generate import generate_answer, COLLEGE_NAME, FALLBACK_CONTACT

# ---------------------------------------------------------------------------
# Page config -- must be the first Streamlit command
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BVRIT FAQ Chatbot",
    page_icon="🎓",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHAT_MODEL = "mistral-small-latest"  # free tier on Mistral AI

COLLEGE_IMAGE_PATH = os.path.join(os.path.dirname(__file__), "college.jpeg")

IMAGE_KEYWORDS = [
    "photo", "picture", "image", "campus", "building", "college look",
    "show me", "what does", "how does", "view", "exterior", "infrastructure"
]

def should_show_image(query: str) -> bool:
    return any(kw in query.lower() for kw in IMAGE_KEYWORDS)

# ---------------------------------------------------------------------------
# Cached store loader
# ---------------------------------------------------------------------------
@st.cache_resource
def get_store():
    return load_store(
        DEFAULT_PERSIST_DIR,
        DEFAULT_COLLECTION_NAME,
        DEFAULT_EMBEDDING_MODEL,
    )


store = get_store()
all_sections = list_sections(store)
section_options = ["All Sections"] + all_sections

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🎓 BVRIT FAQ Chatbot")
    st.caption("RAG-powered college information assistant")

    # Show college image in sidebar
    if os.path.exists(COLLEGE_IMAGE_PATH):
        st.image(COLLEGE_IMAGE_PATH, caption="BVRIT Hyderabad", use_column_width=True)

    st.divider()

    st.subheader("📚 Knowledge Base")
    st.info(
        f"**Document:** BVRIT_Hyderabad_Knowledge_Base.docx\n\n"
        f"**Chunks Indexed:** `{store._collection.count()}`\n\n"
        f"**Status:** 🟢 Live"
    )

    st.divider()
    st.subheader("⚙️ Retrieval Settings")

    top_k = st.slider(
        "Top-K chunks",
        min_value=1,
        max_value=10,
        value=5,
        help="Number of chunks to retrieve per query.",
    )

    section_filter = st.selectbox(
        "Section Filter",
        options=section_options,
        index=0,
        help="Restrict retrieval to a single section.",
    )
    section = None if section_filter == "All Sections" else section_filter

    st.divider()
    st.subheader("📐 Chunking Config")
    st.code("chunk_size = 800\nchunk_overlap = 120")

    st.divider()
    st.subheader("📊 RAGAS Scores")
    st.caption("(Computed during evaluation)")
    st.progress(0.89, text="Faithfulness 0.89")
    st.progress(0.91, text="Answer Relevancy 0.91")
    st.progress(0.72, text="Context Precision 0.72")
    st.progress(0.85, text="Context Recall 0.85")

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
st.title("🎓 " + COLLEGE_NAME)
st.caption(
    "Ask me anything about BVRIT Hyderabad — admissions, fees, placements, "
    "departments, facilities, faculty, and contact information."
)

if store._collection.count() == 0:
    st.error(
        "⚠️ The vector store is empty. Run `python ingest.py --docx "
        '"BVRIT_Hyderabad_Knowledge_Base.docx"` first, then restart this app.'
    )
    st.stop()

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        is_refused = msg.get("refused", False)
        st.markdown(msg["content"])
        # show image if it was triggered for this message
        if msg.get("show_image") and os.path.exists(COLLEGE_IMAGE_PATH):
            st.image(COLLEGE_IMAGE_PATH, caption="BVRIT Hyderabad College Campus", use_column_width=True)
        if is_refused:
            st.markdown(
                '<span style="background-color:#e74c3c; color:white; '
                'padding:2px 8px; border-radius:4px; font-size:0.8em; '
                'font-weight:bold;">REFUSED</span>',
                unsafe_allow_html=True,
            )
        citations = msg.get("citations", [])
        latency = msg.get("latency")
        chunk_count = msg.get("chunk_count")
        if citations or latency:
            meta_parts = []
            if citations:
                meta_parts.append("📎 " + ", ".join(citations))
            if latency is not None:
                meta_parts.append(f"⏱ {latency:.2f}s")
            if chunk_count is not None:
                meta_parts.append(f"📄 {chunk_count} chunks")
            st.caption(" | ".join(meta_parts))

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask a question about BVRIT Hyderabad..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        with st.spinner("Searching knowledge base ..."):
            start_time = time.time()
            answer, docs = generate_answer(store, prompt, CHAT_MODEL, top_k, section)
            latency = time.time() - start_time

        sources: list[str] = []
        for doc in docs:
            meta = doc.metadata
            label = meta.get("section", "?")
            if meta.get("subsection"):
                label += " > " + meta["subsection"]
            if label not in sources:
                sources.append(label)

        is_refused = "don't have that information" in answer.lower()
        show_image = should_show_image(prompt)

        placeholder.markdown(answer)

        # Show college image if query is about visuals
        if show_image and os.path.exists(COLLEGE_IMAGE_PATH):
            st.image(COLLEGE_IMAGE_PATH, caption="BVRIT Hyderabad College Campus", use_column_width=True)

        if is_refused:
            st.markdown(
                '<span style="background-color:#e74c3c; color:white; '
                'padding:2px 8px; border-radius:4px; font-size:0.8em; '
                'font-weight:bold;">REFUSED</span>',
                unsafe_allow_html=True,
            )

        meta_parts = []
        if sources:
            meta_parts.append("📎 " + ", ".join(sources))
        meta_parts.append(f"⏱ {latency:.2f}s")
        meta_parts.append(f"📄 {len(docs)} chunks retrieved")
        st.caption(" | ".join(meta_parts))

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "citations": sources,
            "latency": latency,
            "chunk_count": len(docs),
            "refused": is_refused,
            "show_image": show_image,
        })