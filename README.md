# Document Intelligence Agent

> Upload a contract or legal document, get an AI analysis: extracted clauses, flagged risky language, risk scores, and a Q&A interface.

**Demo:** [Live Streamlit →]()

**Repo:** [github.com/abangrephol/document-intelligence-agent →]()

---

## What This Project Demonstrates

**Real-world legal/enterprise workflow: document → structured extraction → risk flagging → Q&A.**

Upload any PDF contract and the agent:
1. Extracts text and segments into clauses
2. Flags risky language (liability, termination, IP, indemnification)
3. Assigns risk scores per clause and overall
4. Lets you ask natural-language questions about the document

**Stack:**
- **PyMuPDF** — fast PDF text extraction
- **LangChain** — clause extraction via LLM
- **ChromaDB** — stores extracted clauses per document for fast retrieval
- **Ollama (`qwen3.5:9b`)** — local LLM for analysis

---

## Architecture

```
PDF Upload
    │
    ▼
┌──────────────┐
│ PDF Text      │  PyMuPDF extracts full text per page
│ Extraction    │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Clause        │  LLM segments text into clauses
│ Segmentation  │  Each clause: {id, type, text, summary}
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Risk          │  LLM flags risky clauses by category
│ Scoring       │  1=low, 2=medium, 3=high risk
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ ChromaDB      │  Store clauses + embeddings
│ Storage       │  Enables semantic Q&A over the document
└──────┬───────┘
       │
       ▼
     Q&A Interface
```

---

## Running Locally

```bash
git clone https://github.com/abangrephol/document-intelligence-agent
cd document-intelligence-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run streamlit_app.py
```

---

## Key Decisions

| Decision | Why |
|----------|-----|
| PyMuPDF over pdfplumber | Faster, handles scanned PDFs via text layer |
| Clause-level over document-level | Granular risk flags are actionable; whole-doc summary is too coarse |
| ChromaDB per document | Each uploaded doc gets its own collection; isolation prevents cross-contamination |
| Q&A on top of extraction | Once structured, the document becomes a knowledge base |

---

## Extend

- **Multi-document comparison** — side-by-side clause comparison across contracts
- **Redline generation** — suggest revised language for flagged risky clauses
- **Entity extraction** — parties, dates, jurisdiction, governing law
- **Summary export** — generate a one-page risk summary PDF
- **Approval workflow** — mark clauses as accepted/rejected/negotiate

---

## Files

```
extractor.py       — PDF text extraction + clause segmentation
risk_analyzer.py   — Flag risky clauses + assign risk scores
retriever.py       — ChromaDB storage + semantic Q&A
agent.py           — CLI for quick analysis
streamlit_app.py   — Web UI: upload → analyze → Q&A
requirements.txt
```
