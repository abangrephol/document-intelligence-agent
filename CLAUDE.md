# Development Notes

## Architecture

```
extractor.py   → risk_analyzer.py → retriever.py → agent.py / streamlit_app.py
```

## Ollama

Model: `qwen3.5:9b`  
Base URL: `http://localhost:11434`

## Testing

```bash
source .venv/bin/activate
# Quick test: extract + analyze a PDF
python -c "
from extractor import extract_pdf
from risk_analyzer import analyze_document
text = extract_pdf('path/to/doc.pdf')
print(analyze_document(text[:2000]))
"
```

## ChromaDB

Per-document collections: `~/.chromadb/document-intelligence/`  
Each upload gets a collection named from the file hash.
