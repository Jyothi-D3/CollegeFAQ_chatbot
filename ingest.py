"""
Phase 1 -- Ingest and index
============================
Loads the college knowledge-base .docx, splits it into chunks that respect
the document's own section/subsection headings, embeds each chunk, and
persists everything to a local ChromaDB collection.

Design decisions (see README section at the bottom for the full rationale):
  * We DON'T use LangChain's Docx2txtLoader, because it flattens the .docx
    to plain text and throws away heading styles. Our document's headings
    are exactly what should drive chunk boundaries, so we parse the .docx
    directly with python-docx (walking paragraphs *and* tables in document
    order) and keep track of which Heading 1 / Heading 2 each block of text
    falls under.
  * Within each subsection we still run RecursiveCharacterTextSplitter, so
    a long subsection (e.g. "Fee Structure") gets split into multiple
    right-sized chunks instead of becoming one giant chunk.
  * chunk_size=800 / chunk_overlap=120 (~15%): most subsections in a
    college FAQ doc (a paragraph or two, or one table) comfortably fit in
    single or low-double-digit chunks at this size, and the overlap is
    enough to keep a fact from being orphaned exactly on a chunk boundary
    (e.g. a fee amount split from the branch name it belongs to) without
    bloating the index with heavily duplicated text.
  * Every chunk carries metadata: source filename, section (H1), subsection
    (H2, if any), and a chunk_index -- this is what powers metadata-filtered
    retrieval in Phase 2 (e.g. "only search the Fee Structure section").

Usage:
    python ingest.py --docx "BVRIT_Hyderabad_Knowledge_Base.docx"

Environment:
    OPENAI_API_KEY   -- required, used for the embedding model
    OPENAI_BASE_URL  -- optional, point this at OpenRouter's endpoint if
                        you're routing embeddings through OpenRouter instead
                        of OpenAI directly (only set this if your OpenRouter
                        plan actually supports the embeddings endpoint --
                        otherwise just use a regular OpenAI key here).
"""

from __future__ import annotations  # lets `str | None` etc. work on Python < 3.10

import argparse
import os
import sys
from dataclasses import dataclass, field

from docx import Document as DocxDocument
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph


# --------------------------------------------------------------------------
# 1. Parse the .docx in document order (paragraphs AND tables), tracking
#    which Heading 1 / Heading 2 each block currently falls under.
# --------------------------------------------------------------------------

@dataclass
class SectionBlock:
    section: str            # Heading 1 text (e.g. "4. Fee Structure")
    subsection: str | None  # Heading 2 text (e.g. "B.Tech Tuition & Admission Fee by Branch")
    text: str                # the actual content for this block


def iter_block_items(document: DocxDocument):
    """Yield paragraphs and tables in the order they appear in the document body."""
    parent_elm = document.element.body
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def table_to_text(table: Table) -> str:
    """Flatten a Word table into readable 'Header: value | Header: value' rows,
    so table facts survive as plain text chunks the embedding model can index."""
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    if not rows:
        return ""
    header, *body = rows
    lines = []
    for row in body:
        pairs = [f"{h}: {v}" for h, v in zip(header, row) if v]
        lines.append(" | ".join(pairs))
    return "\n".join(lines)


def parse_docx_into_blocks(path: str) -> list[SectionBlock]:
    doc = DocxDocument(path)
    blocks: list[SectionBlock] = []

    current_section = "Untitled"
    current_subsection: str | None = None
    buffer: list[str] = []

    def flush():
        text = "\n".join(t for t in buffer if t.strip())
        if text.strip():
            blocks.append(SectionBlock(current_section, current_subsection, text))
        buffer.clear()

    for item in iter_block_items(doc):
        if isinstance(item, Paragraph):
            style_obj = item.style
            style = (style_obj.name or "").lower() if style_obj is not None else ""
            text = item.text.strip()
            if not text:
                continue
            if style.startswith("heading 1") or style == "title":
                flush()
                current_section = text
                current_subsection = None
            elif style.startswith("heading 2"):
                flush()
                current_subsection = text
            else:
                prefix = "- " if style.startswith("list") else ""
                buffer.append(prefix + text)
        elif isinstance(item, Table):
            table_text = table_to_text(item)
            if table_text:
                buffer.append(table_text)

    flush()
    # Drop front-matter captured before the first real Heading 1 (title page, etc.)
    return [b for b in blocks if b.section != "Untitled"]


# --------------------------------------------------------------------------
# 2. Split each section/subsection block into right-sized chunks and attach
#    metadata. Chunking never crosses a subsection boundary.
# --------------------------------------------------------------------------

def chunk_blocks(blocks: list[SectionBlock], chunk_size: int, chunk_overlap: int, source_name: str):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for block in blocks:
        pieces = splitter.split_text(block.text)
        for i, piece in enumerate(pieces):
            chunks.append({
                "text": piece,
                "metadata": {
                    "source": source_name,
                    "section": block.section,
                    "subsection": block.subsection or "",
                    "chunk_index": i,
                },
            })
    return chunks


# --------------------------------------------------------------------------
# 3. Embed + persist to ChromaDB, then verify by reloading.
# --------------------------------------------------------------------------

def build_index(chunks, persist_dir: str, collection_name: str, embedding_model: str):
    from langchain_openai import OpenAIEmbeddings
    from langchain_chroma import Chroma
    from langchain_core.documents import Document as LCDocument

    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        base_url=os.environ.get("OPENAI_BASE_URL"),  # None -> default OpenAI endpoint
    )

    lc_docs = [LCDocument(page_content=c["text"], metadata=c["metadata"]) for c in chunks]

    store = Chroma.from_documents(
        documents=lc_docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_dir,
    )
    return store


def verify_persistence(persist_dir: str, collection_name: str, embedding_model: str, expected_count: int):
    """Reload the store from disk (fresh client) and confirm the chunk count matches."""
    from langchain_openai import OpenAIEmbeddings
    from langchain_chroma import Chroma

    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )
    reloaded = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    actual_count = reloaded._collection.count()
    print(f"\n[verify] Reloaded '{collection_name}' from '{persist_dir}'")
    print(f"[verify] Expected chunk count: {expected_count} | Actual: {actual_count} "
          f"| {'MATCH ✅' if actual_count == expected_count else 'MISMATCH ❌'}")
    return actual_count == expected_count


# --------------------------------------------------------------------------
# 4. CLI
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Phase 1: ingest and index the college knowledge-base doc.")
    ap.add_argument("--docx", required=True, help="Path to the college knowledge-base .docx")
    ap.add_argument("--persist-dir", default="./chroma_db", help="Directory to persist the vector store")
    ap.add_argument("--collection-name", default="college_faq", help="Chroma collection name")
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--chunk-overlap", type=int, default=120)
    ap.add_argument("--embedding-model", default="text-embedding-3-small")
    ap.add_argument("--dry-run", action="store_true",
                     help="Parse and chunk only -- skip embedding/Chroma (no API key needed). "
                          "Useful for sanity-checking chunking before spending API credits.")
    args = ap.parse_args()

    if not os.path.exists(args.docx):
        print(f"File not found: {args.docx}", file=sys.stderr)
        sys.exit(1)

    print(f"[1/4] Parsing {args.docx} ...")
    blocks = parse_docx_into_blocks(args.docx)
    print(f"      -> {len(blocks)} section/subsection blocks found")
    sections = sorted(set(b.section for b in blocks))
    for s in sections:
        print(f"         - {s}")

    if args.dry_run:
        print("\n[dry-run] Skipping chunking (needs langchain_text_splitters) and embedding.")
        return

    print(f"\n[2/4] Chunking (size={args.chunk_size}, overlap={args.chunk_overlap}) ...")
    source_name = os.path.basename(args.docx)
    chunks = chunk_blocks(blocks, args.chunk_size, args.chunk_overlap, source_name)
    print(f"      -> {len(chunks)} total chunks")

    by_section = {}
    for c in chunks:
        by_section.setdefault(c["metadata"]["section"], 0)
        by_section[c["metadata"]["section"]] += 1
    for s, n in by_section.items():
        print(f"         - {s}: {n} chunks")

    if not os.environ.get("OPENAI_API_KEY"):
        print("\nOPENAI_API_KEY is not set -- cannot embed. Set it and re-run, "
              "or use --dry-run to just check chunking.", file=sys.stderr)
        sys.exit(1)

    print(f"\n[3/4] Embedding with '{args.embedding_model}' and writing to '{args.persist_dir}' ...")
    build_index(chunks, args.persist_dir, args.collection_name, args.embedding_model)
    print(f"      -> indexed {len(chunks)} chunks into collection '{args.collection_name}'")

    print("\n[4/4] Verifying persistence (reload from disk in a fresh client) ...")
    verify_persistence(args.persist_dir, args.collection_name, args.embedding_model, expected_count=len(chunks))


if __name__ == "__main__":
    main()