"""
PDF Extractor — extract text and segment into clauses.

Usage:
  python extractor.py path/to/contract.pdf
"""

from __future__ import annotations
import hashlib
import os
import re
from dataclasses import dataclass
from typing import Optional

import fitz  # PyMuPDF


# ─── Data Structures ─────────────────────────────────────────────────────────

@dataclass
class Clause:
    """A discrete clause or section from a document."""
    id: str
    type: str           # e.g. "indemnification", "termination", "confidentiality"
    text: str
    summary: str = ""


@dataclass
class ExtractedDocument:
    """A document with extracted text and clauses."""
    filename: str
    total_chars: int
    pages: int
    text: str
    clauses: list[Clause]
    collection_name: str


# ─── Text Extraction ─────────────────────────────────────────────────────────

def extract_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF using PyMuPDF.

    Handles:
    - Standard text-based PDFs
    - Multi-page documents
    - Whitespace preservation
    """
    text_parts = []
    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, 1):
            text = page.get_text("text")
            if text.strip():
                text_parts.append(f"[Page {page_num}]\n{text}")

    full_text = "\n\n".join(text_parts)

    # Clean up excessive whitespace
    full_text = re.sub(r'\n{3,}', '\n\n', full_text)
    full_text = re.sub(r' {2,}', ' ', full_text)

    return full_text


def extract_pdf_bytes(bytes_data: bytes) -> str:
    """Extract text from PDF bytes (for Streamlit uploaded files)."""
    import io
    doc = fitz.open(stream=bytes_data, filetype="pdf")
    text_parts = []
    for page_num, page in enumerate(doc, 1):
        text = page.get_text("text")
        if text.strip():
            text_parts.append(f"[Page {page_num}]\n{text}")
    doc.close()
    full_text = "\n\n".join(text_parts)
    full_text = re.sub(r'\n{3,}', '\n\n', full_text)
    return full_text


# ─── Clause Segmentation ──────────────────────────────────────────────────────

def segment_into_clauses(
    text: str,
    model_name: str = "qwen3.5:9b",
    base_url: str = "http://localhost:11434",
) -> list[Clause]:
    """Use LLM to segment document text into discrete clauses.

    The LLM identifies clause boundaries and classifies each by type:
    - termination, liability, indemnification, confidentiality,
    - governing_law, assignment, force_majeure, payment_terms, etc.
    """
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage

    model = ChatOllama(model=model_name, base_url=base_url, temperature=0.1)

    # Truncate if too long — process in chunks of ~3000 chars
    chunks = _split_into_chunks(text, max_chars=3000)
    all_clauses: list[Clause] = []

    for chunk_idx, chunk in enumerate(chunks):
        prompt = f"""You are a legal document analyst. Given a section of a contract, identify and
classify each discrete clause or paragraph.

For each clause, output a JSON object with:
- id: short identifier like "clause_1", "clause_2"
- type: legal category (use one of: termination, liability, indemnification,
  confidentiality, governing_law, assignment, force_majeure, payment_terms,
  warranty, intellectual_property, limitation_of_liability, penalty,
  dispute_resolution, general, other)
- text: the full clause text verbatim
- summary: 1-sentence plain-language summary of what this clause means

Output ONLY a valid JSON array. No text before or after the array.

DOCUMENT SECTION:
{chunk}

JSON:"""

        try:
            response = model.invoke([HumanMessage(content=prompt)])
            clauses = _parse_clauses(response.content.strip(), prefix=f"{chunk_idx+1}_")
            all_clauses.extend(clauses)
        except Exception as e:
            # Fallback: treat the whole chunk as one general clause
            all_clauses.append(Clause(
                id=f"clause_{chunk_idx+1}_fallback",
                type="general",
                text=chunk[:500],
                summary="(Analysis failed — manual review recommended)",
            ))

    return all_clauses


def _split_into_chunks(text: str, max_chars: int = 3000) -> list[str]:
    """Split text into manageable chunks, respecting paragraph boundaries."""
    paragraphs = re.split(r'\n\n+', text)
    chunks, current = [], ""

    for para in paragraphs:
        if len(current) + len(para) <= max_chars:
            current += ("\n\n" if current else "") + para
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks


def _parse_clauses(json_text: str, prefix: str = "") -> list[Clause]:
    """Parse LLM JSON output into Clause objects."""
    import json

    # Strip markdown fences
    if json_text.startswith("```"):
        lines = json_text.strip().split("\n")
        json_text = "\n".join(lines[1:-1])

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError:
        # Try to find JSON array in text
        match = re.search(r'\[[\s\S]+]', json_text)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                return []
        return []

    clauses = []
    for item in data:
        clauses.append(Clause(
            id=prefix + item.get("id", f"clause_{len(clauses)+1}"),
            type=item.get("type", "general"),
            text=item.get("text", ""),
            summary=item.get("summary", ""),
        ))
    return clauses


# ─── Collection Naming ───────────────────────────────────────────────────────

def make_collection_name(filename: str) -> str:
    """Generate a safe ChromaDB collection name from a filename."""
    safe = re.sub(r'[^a-zA-Z0-9]', '_', filename)
    hash_suffix = hashlib.md5(safe.encode()).hexdigest()[:8]
    return f"doc_{hash_suffix}_{abs(hash(safe)) % (10**8)}"


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Extract text and clauses from a PDF")
    parser.add_argument("pdf", help="Path to PDF file")
    parser.add_argument("--model", default="qwen3.5:9b")
    args = parser.parse_args()

    print(f"Extracting: {args.pdf}")
    text = extract_pdf(args.pdf)
    print(f"Extracted {len(text)} chars")

    print("Segmenting into clauses...")
    clauses = segment_into_clauses(text, model_name=args.model)
    print(f"Found {len(clauses)} clauses:\n")

    for c in clauses:
        print(f"[{c.id}] ({c.type}) {c.text[:100]}...")


if __name__ == "__main__":
    main()
