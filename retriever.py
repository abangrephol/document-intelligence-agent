"""
Clause Retriever — ChromaDB storage and semantic Q&A over extracted clauses.

Usage:
  store_clauses(collection_name, clauses)
  results = retrieve("question about indemnification", collection_name)
"""

from __future__ import annotations
import hashlib
import os
from dataclasses import dataclass

import chromadb

PERSIST_DIR = os.path.expanduser("~/.chromadb/document-intelligence")


@dataclass
class RetrievedClause:
    """A clause retrieved from the vector store."""
    clause_id: str
    type: str
    text: str
    summary: str
    score: float
    risk_level: int | None = None
    risk_category: str | None = None


# ─── Storage ─────────────────────────────────────────────────────────────────

def get_client():
    os.makedirs(PERSIST_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=PERSIST_DIR)


def store_clauses(
    collection_name: str,
    clauses: list,
    risk_assignments: dict | None = None,  # clause_id -> ClauseRisk
    embed_model: str = "all-MiniLM-L6-v2",
) -> int:
    """Store clauses in ChromaDB with embeddings.

    risk_assignments: optional dict mapping clause_id -> ClauseRisk for metadata enrichment.

    Returns number of clauses stored.
    """
    from sentence_transformers import SentenceTransformer

    if not clauses:
        return 0

    client = get_client()
    collection = client.get_or_create_collection(name=collection_name)

    # Embed clause texts
    model = SentenceTransformer(embed_model)
    texts = [c.text for c in clauses]
    embeddings = model.encode(texts, show_progress_bar=False, batch_size=100)

    # Prepare records
    ids, docs, metas, embs = [], [], [], []
    for i, clause in enumerate(clauses):
        clause_id = clause.id
        risk = (risk_assignments or {}).get(clause_id)

        ids.append(f"clause_{i}")
        docs.append(clause.text)
        embs.append(embeddings[i].tolist())
        metas.append({
            "clause_id": clause_id,
            "type": clause.type,
            "summary": clause.summary,
            "risk_level": risk.risk_level if risk else None,
            "risk_category": risk.risk_category if risk else None,
        })

    # Clear existing and add fresh
    try:
        existing = collection.get()
        if existing.get("ids"):
            collection.delete(ids=existing["ids"])
    except Exception:
        pass

    collection.add(ids=ids, embeddings=embs, documents=docs, metadatas=metas)
    return len(clauses)


def retrieve(
    query: str,
    collection_name: str,
    n_results: int = 5,
    embed_model: str = "all-MiniLM-L6-v2",
    risk_filter: int | None = None,  # Only return clauses with this risk level
) -> list[RetrievedClause]:
    """Semantic search over stored clauses."""
    from sentence_transformers import SentenceTransformer

    client = get_client()
    try:
        collection = client.get_collection(collection_name)
    except Exception:
        return []

    # Embed query
    model = SentenceTransformer(embed_model)
    query_embedding = model.encode([query], show_progress_bar=False)[0]

    # Search
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    for i, doc in enumerate(results.get("documents", [[]])[0]):
        meta = results.get("metadatas", [[{}]])[0][i]
        distance = results.get("distances", [[1.0]])[0][i]
        score = max(0.0, 1.0 - distance) if distance is not None else 0.0

        r = RetrievedClause(
            clause_id=meta.get("clause_id", ""),
            type=meta.get("type", ""),
            text=doc,
            summary=meta.get("summary", ""),
            score=score,
            risk_level=meta.get("risk_level"),
            risk_category=meta.get("risk_category"),
        )

        if risk_filter is None or r.risk_level == risk_filter:
            retrieved.append(r)

    return retrieved


def delete_collection(collection_name: str) -> bool:
    """Delete a document's clause collection."""
    client = get_client()
    try:
        client.delete_collection(collection_name)
        return True
    except Exception:
        return False


def list_collections() -> list[dict]:
    """List all stored document collections."""
    client = get_client()
    out = []
    for coll in client.list_collections():
        try:
            count = coll.count()
            meta = coll.metadata or {}
            out.append({
                "name": coll.name,
                "count": count,
                "source": meta.get("source", "unknown"),
            })
        except Exception:
            out.append({"name": coll.name, "count": 0, "source": "unknown"})
    return out


# ─── Q&A ─────────────────────────────────────────────────────────────────────

def answer_question(
    question: str,
    collection_name: str,
    retrieved_clauses: list[RetrievedClause],
    model_name: str = "qwen3.5:9b",
    base_url: str = "http://localhost:11434",
) -> str:
    """Generate an answer to a question about the document, grounded in retrieved clauses."""
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage

    if not retrieved_clauses:
        return "No relevant clauses found in the document to answer this question."

    context_sections = []
    for i, c in enumerate(retrieved_clauses, 1):
        risk_tag = f" [Risk: {c.risk_category}, level {c.risk_level}]" if c.risk_level else ""
        context_sections.append(
            f"[Clause {i}{risk_tag}]\n"
            f"Type: {c.type}\n"
            f"{c.text}"
        )
    context = "\n\n---\n\n".join(context_sections)

    prompt = f"""You are a legal document analyst answering questions about a contract.

Answer the user's question based ONLY on the retrieved clauses below.
If the retrieved clauses do not contain enough information to answer, say so.
Do not make up or infer information not present in the clauses.

USER'S QUESTION: {question}

RETRIEVED CLAUSES:
{context}

ANSWER:"""

    model = ChatOllama(model=model_name, base_url=base_url, temperature=0.2)
    response = model.invoke([HumanMessage(content=prompt)])
    return response.content.strip()
