# RAG-as-a-Service (Google Gemini File Search & Ragie.ai + Claude)

A document Q&A app built with **Streamlit** supporting two backends:
1. **Google Gemini (Default, Single Key):** **Gemini File Search** handles ingestion, chunking, embeddings, and retrieval; **Gemini 4** (`gemini-4-hydrogen`) streams grounded answers with citations via the Interactions API.
2. **Ragie.ai + Claude:** **Ragie.ai** handles ingestion, chunking, and hybrid retrieval; **Claude** (`claude-sonnet-5-5`) streams answers.

## Features
- Single-key **Google Gemini** mode (`GEMINI_API_KEY`) or dual-key **Ragie.ai + Claude** mode (`RAGIE_API_KEY` + `ANTHROPIC_API_KEY`)
- Direct file upload (PDF, TXT, MD, CSV, JSON, HTML, DOCX) in Gemini mode, plus document URL ingestion with indexing status polling in both modes
- Multi-turn chat with streaming answers and expandable source/page citations
- List and delete indexed documents
- Keys from `.env` or the sidebar; model selection in the UI
- Unit and Streamlit `AppTest` suites with mocked APIs

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY (or RAGIE_API_KEY + ANTHROPIC_API_KEY)
streamlit run app.py
```
Open http://localhost:8501, pick your backend provider in the sidebar, click **Connect**, upload a document or URL, then ask questions.

## Layout
```text
app.py             Streamlit UI
rag_pipeline.py    Gemini File Search & Ragie + Claude pipelines (UI-independent)
tests/             pytest + Streamlit AppTest suite
```

## Tests
```bash
pytest -v
```

## Notes
- Documents are scoped to `DEFAULT_SCOPE = "tutorial"` (used as the Gemini File Search store display name or Ragie `metadata.scope`). Change `DEFAULT_SCOPE` to separate projects or users.
- Default models are `gemini-4-hydrogen` (Google Gemini) and `claude-sonnet-5-5` (Claude); override in `.env` or the sidebar.
