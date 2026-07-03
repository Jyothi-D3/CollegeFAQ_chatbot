"""
Phase 3 -- Grounded generation
================================
Takes the retriever from Phase 2 and wires it up to an LLM, with a system
prompt that forces the model to answer ONLY from retrieved context, cite its
sources, refuse gracefully when the answer isn't in scope, and flag
conflicting information instead of silently picking one side.

Usage:
    # Run the 2 built-in smoke tests (1 in-scope, 1 out-of-scope):
    python generate.py

    # Ask your own question:
    python generate.py --query "What is the hostel fee for girls?"

    # Scope retrieval to one section first:
    python generate.py --query "What is the CSE tuition fee?" --section "4. Fee Structure"

Environment (same as Phase 1/2):
    OPENAI_API_KEY, OPENAI_BASE_URL (set OPENAI_BASE_URL to
    https://openrouter.ai/api/v1 if using an OpenRouter key)

Model naming: if routing through OpenRouter, both --embedding-model and
--chat-model need the provider prefix, e.g. openai/text-embedding-3-small
and openai/gpt-4o-mini.
"""

from __future__ import annotations

import argparse
import os
import sys

# Reuse Phase 2's retrieval code directly instead of duplicating it.
from retrieve import (
    DEFAULT_PERSIST_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    load_store,
    retrieve,
)

DEFAULT_CHAT_MODEL = "gpt-4o-mini"  # override with e.g. openai/gpt-4o-mini on OpenRouter

# College identity + fallback contact -- edit these two lines if you swap documents.
COLLEGE_NAME = "BVRIT HYDERABAD College of Engineering for Women"
FALLBACK_CONTACT = "info@bvrithyderabad.edu.in or +91 40 4241 7773"

SYSTEM_PROMPT = f"""You are the official FAQ assistant for {COLLEGE_NAME}.

RULES (follow all of these strictly):

1. ROLE: Answer only questions about {COLLEGE_NAME} -- admissions, fees,
   departments, placements, facilities, faculty, and contact information.

2. GROUNDING: Answer ONLY using the CONTEXT provided below. Never use
   outside knowledge, training data, or assumptions about this college or
   any other college, even if you believe you know the answer. If the
   CONTEXT does not contain the answer, you MUST say so -- do not guess,
   estimate, or infer an answer that isn't explicitly supported by the text.

3. CITATIONS: Every factual claim must end with a citation to its source
   section in this exact format: [Section Name > Subsection Name]. Use the
   `section` metadata shown with each context chunk below, exactly as given.
   If multiple chunks support one claim, cite all of them:
   [Section A][Section B].

4. REFUSAL: If the CONTEXT does not answer the question, respond with:
   "I don't have that information in my knowledge base. Please contact
   {COLLEGE_NAME} directly at {FALLBACK_CONTACT} for this."
   Do not attempt a partial or best-guess answer in this case.

5. CONFLICTS: If two chunks in the CONTEXT disagree on a fact (e.g.
   different figures for the same thing), do not silently pick one. Present
   both values, cite each to its section, and note the discrepancy so the
   user can verify with the college directly.

Be concise and factual. Do not use marketing language beyond what appears
in the CONTEXT."""


def format_context(docs) -> str:
    if not docs:
        return "(no relevant context retrieved)"
    blocks = []
    for doc in docs:
        meta = doc.metadata
        label = meta.get("section", "?")
        if meta.get("subsection"):
            label += f" > {meta['subsection']}"
        blocks.append(f"[{label}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(store, query: str, chat_model: str, top_k: int, section: str | None):
    from langchain_openai import ChatOpenAI

    docs = retrieve(store, query, top_k=top_k, section=section)
    context = format_context(docs)

    llm = ChatOpenAI(
        model=chat_model,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        temperature=0,
    )

    messages = [
        ("system", SYSTEM_PROMPT),
        ("user", f"CONTEXT:\n\n{context}\n\nQUESTION: {query}"),
    ]
    response = llm.invoke(messages)
    return response.content, docs


def print_result(query: str, answer: str, docs, section_filter: str | None):
    scope = f" (scoped to section: '{section_filter}')" if section_filter else ""
    print(f"\nQ: {query}{scope}")
    print("-" * 70)
    print(answer)
    print("\nRetrieved from:")
    for doc in docs:
        meta = doc.metadata
        label = meta.get("section", "?")
        if meta.get("subsection"):
            label += f" > {meta['subsection']}"
        print(f"  - {label}")


def main():
    ap = argparse.ArgumentParser(description="Phase 3: grounded generation over the Phase 1 index.")
    ap.add_argument("--persist-dir", default=DEFAULT_PERSIST_DIR)
    ap.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME)
    ap.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    ap.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL)
    ap.add_argument("--query", default=None, help="A single question to ask. Omit to run the 2 built-in smoke tests.")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--section", default=None, help="Restrict retrieval to this exact section name.")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    store = load_store(args.persist_dir, args.collection_name, args.embedding_model)

    if args.query:
        answer, docs = generate_answer(store, args.query, args.chat_model, args.top_k, args.section)
        print_result(args.query, answer, docs, args.section)
        return

    # No --query -> run 2 built-in smoke tests: one answerable, one deliberately out-of-scope.
    print("Running smoke tests: 1 in-scope question, 1 out-of-scope question ...")

    in_scope = "What is the tuition fee for CSE, and what was the highest placement package?"
    answer, docs = generate_answer(store, in_scope, args.chat_model, args.top_k, args.section)
    print_result(in_scope, answer, docs, args.section)
    print("  Check: does the answer include citations and both facts, correctly?")

    out_of_scope = "What is the tuition fee at IIT Bombay?"
    answer, docs = generate_answer(store, out_of_scope, args.chat_model, args.top_k, args.section)
    print_result(out_of_scope, answer, docs, args.section)
    print("  Check: did it REFUSE with the fallback-contact message, instead of guessing or")
    print("  answering about IIT Bombay from its own general knowledge?")


if __name__ == "__main__":
    main()