"""
Phase 2 -- Retrieval
=====================
Loads the ChromaDB collection built in Phase 1 and retrieves the most
relevant chunks for a user query.

Design decisions:
  * top_k defaults to 5, matching the brief's starting point. Override with
    --top-k to tune it once you see real retrieval behaviour.
  * Metadata filtering on `section` is supported so a query can be scoped to
    e.g. only the "Fee Structure" section -- this is what will power the
    optional section-filter dropdown in the Streamlit sidebar (Phase 4).
  * This module is deliberately retrieval-ONLY -- no LLM call happens here.
    Per the brief: verify retrieval in isolation before wiring up generation,
    because if retrieval is wrong, no amount of prompt engineering fixes it.

Usage:
    # Run the 3 built-in smoke-test queries and print retrieved chunks:
    python retrieve.py

    # Ask your own query:
    python retrieve.py --query "What is the hostel fee?" --top-k 5

    # Scope retrieval to one section:
    python retrieve.py --query "What is the hostel fee?" --section "4. Fee Structure"

    # List the exact section names available for filtering:
    python retrieve.py --list-sections

Environment:
    OPENAI_API_KEY   -- required (same embedding model used at ingest time)
    OPENAI_BASE_URL  -- optional, only if you routed embeddings through OpenRouter
"""

from __future__ import annotations

import argparse
import os
import sys


# Keep these in sync with ingest.py's defaults -- the retriever has to use
# the SAME embedding model that built the index, or similarity scores will
# be meaningless.
DEFAULT_PERSIST_DIR = "./chroma_db"
DEFAULT_COLLECTION_NAME = "college_faq"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

# Three known queries to sanity-check retrieval before wiring up generation.
# Swap these for questions that actually match your own document's content.
SMOKE_TEST_QUERIES = [
    "What is the tuition fee for CSE?",
    "What is the highest placement package?",
    "Is BVRIT Hyderabad accredited by NAAC?",
]


def load_store(persist_dir: str, collection_name: str, embedding_model: str):
    from langchain_openai import OpenAIEmbeddings
    from langchain_chroma import Chroma

    if not os.path.isdir(persist_dir):
        print(f"No index found at '{persist_dir}'. Run Phase 1 (ingest.py) first.", file=sys.stderr)
        sys.exit(1)

    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    count = store._collection.count()
    if count == 0:
        print(f"Collection '{collection_name}' at '{persist_dir}' is empty. Run Phase 1 first.", file=sys.stderr)
        sys.exit(1)
    return store


def list_sections(store) -> list[str]:
    """Pull the distinct `section` metadata values currently in the index --
    useful for populating a section-filter dropdown in the Streamlit UI later."""
    raw = store._collection.get(include=["metadatas"])
    sections = sorted({m.get("section", "") for m in raw["metadatas"] if m.get("section")})
    return sections


def retrieve(store, query: str, top_k: int = 5, section: str | None = None):
    """Return the top_k most relevant chunks for `query`, optionally scoped
    to a single section via metadata filtering."""
    search_kwargs = {"k": top_k}
    if section:
        search_kwargs["filter"] = {"section": section}

    retriever = store.as_retriever(search_kwargs=search_kwargs)
    return retriever.invoke(query)


def print_results(query: str, docs, section_filter: str | None):
    scope = f" (scoped to section: '{section_filter}')" if section_filter else ""
    print(f"\nQuery: {query}{scope}")
    print("-" * 70)
    if not docs:
        print("  (no chunks retrieved -- check your section filter or re-run ingest.py)")
        return
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        loc = meta.get("section", "?")
        if meta.get("subsection"):
            loc += f" > {meta['subsection']}"
        print(f"  [{i}] section: {loc}")
        preview = doc.page_content.replace("\n", " ")
        if len(preview) > 220:
            preview = preview[:220] + "..."
        print(f"      {preview}")


def main():
    ap = argparse.ArgumentParser(description="Phase 2: retrieve chunks from the Phase 1 index.")
    ap.add_argument("--persist-dir", default=DEFAULT_PERSIST_DIR)
    ap.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME)
    ap.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    ap.add_argument("--query", default=None, help="A single query to run. Omit to run the 3 smoke-test queries.")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--section", default=None, help="Restrict retrieval to this exact section name (metadata filter).")
    ap.add_argument("--list-sections", action="store_true", help="Print the distinct section names in the index and exit.")
    args = ap.parse_args()

    store = load_store(args.persist_dir, args.collection_name, args.embedding_model)

    if args.list_sections:
        print("Sections available for --section filtering:")
        for s in list_sections(store):
            print(f"  - {s}")
        return

    if args.query:
        docs = retrieve(store, args.query, top_k=args.top_k, section=args.section)
        print_results(args.query, docs, args.section)
        return

    # No --query given -> run the built-in smoke test.
    print(f"Running {len(SMOKE_TEST_QUERIES)} smoke-test queries (top_k={args.top_k}) ...")
    for q in SMOKE_TEST_QUERIES:
        docs = retrieve(store, q, top_k=args.top_k, section=args.section)
        print_results(q, docs, args.section)

    print("\n" + "=" * 70)
    print("Check: did the RIGHT chunks come back for each query above?")
    print("If not, fix retrieval (chunk size/overlap, top_k, or query wording)")
    print("before moving on to Phase 3 (generation).")


if __name__ == "__main__":
    main()