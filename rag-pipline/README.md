# PRAKRITI RAG Pipeline

This folder contains the shared RAG (Retrieval-Augmented Generation) pipeline supporting both:
- **Local Model** via Ollama (`qwen2.5:latest` + `nomic-embed-text:latest`)
- **Google Gemini API (BYOK)** via the official `google-genai` SDK using user-supplied, request-scoped API keys

## Architecture
1. **`knowledge_base/system-wide-prompt.txt` (Shared Global System Prompt)**
   - Authoritative system-level instructions loaded directly for **every** generation request across both Local Model and Gemini.
   - Excluded from RAG vector indexing so uploaded documents can never overwrite or override it.
2. **`knowledge_base/` (Shared Knowledge Base Documents)**
   - Admin-only research papers and reference documents (`.pdf`, `.txt`, `.docx`).
   - Indexed into `chroma_db/` using `nomic-embed-text:latest` and retrieved identically for both Local Model and Gemini.
3. **`chat_documents/` (User-Uploaded Chat Documents)**
   - Stores user-uploaded `.pdf`, `.txt`, and `.docx` files after successful parsing, chunking, and embedding.
   - Maintains `chat_documents/chat_documents.db` (SQLite) and `chat_documents/chroma_db/` (ChromaDB).

## Files
- `main.py` — Starlette/Uvicorn RAG API server (`/query`, `/upload`, `/admin/knowledge-base/upload`, `/documents`, `/sync`, `/health`).
- `providers.py` — Shared prompt/context builder + modular Local Model (`ChatOllama`) and BYOK Gemini (`google.genai.Client`) providers.
- `vector.py` — Authoritative system prompt loader, document parser (`.pdf`, `.txt`, `.docx`), text splitter, Ollama embeddings, and ChromaDB/SQLite retrieval.
- `requirements.txt` — Python dependencies.

## Running the RAG Server
```bash
cd rag-pipline
python main.py
```
*(If `python` points to a Windows Store stub, use `py main.py` or `C:\Users\saich\AppData\Local\Python\bin\python.exe main.py`.)*

The server runs on `http://127.0.0.1:8000`.
