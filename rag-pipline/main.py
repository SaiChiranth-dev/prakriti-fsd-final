# -*- coding: utf-8 -*-
"""
PRAKRITI RAG Pipeline Server (Local Ollama Qwen2.5 + BYOK Google Gemini)
- rag-pipline/knowledge_base/system-wide-prompt.txt : Shared global system prompt.
- rag-pipline/knowledge_base/ : Shared research papers & reference docs (RAG).
- rag-pipline/chat_documents/ : User-uploaded documents (processed files + DB only).
Run with: python main.py
"""

from __future__ import annotations

import asyncio
import hmac
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from providers import (
    GEMINI_MODEL,
    LLM_MODEL,
    ProviderGenerationError,
    ProviderValidationError,
    SUPPORTED_PROVIDERS,
    generate_rag_answer,
)
from vector import (
    CHAT_DOCS_DIR,
    EMBED_MODEL,
    KNOWLEDGE_BASE_DIR,
    SystemPromptUnavailableError,
    delete_chat_document,
    ensure_directories,
    ingest_admin_knowledge_base_file,
    list_chat_documents,
    list_knowledge_base_documents,
    load_system_wide_prompt,
    process_and_store_chat_document,
    sync_knowledge_base,
)

RAG_HOST = os.getenv("RAG_HOST", "127.0.0.1")
RAG_PORT = int(os.getenv("RAG_PORT", "8000"))
RAG_ADMIN_KEY = os.getenv("RAG_ADMIN_KEY", "").strip()
RAG_CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "RAG_CORS_ORIGINS",
        "http://localhost:5000,http://127.0.0.1:5000",
    ).split(",")
    if origin.strip()
]

MAX_QUERY_BODY_BYTES = 256 * 1024
MAX_QUERY_CHARS = 16000
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RAG_RATE_LIMIT_PER_MIN", "30"))

_rate_lock = threading.Lock()
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def _check_rate_limit(bucket_key: str) -> bool:
    """Sliding-window rate limiter returning True if allowed, False if exceeded."""
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    with _rate_lock:
        q = _rate_buckets[bucket_key]
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= RATE_LIMIT_MAX_REQUESTS:
            return False
        q.append(now)
        return True


def _extract_user_id(request: Request, default: str = "default") -> str:
    return (
        request.headers.get("x-user-id")
        or request.query_params.get("user_id")
        or default
    )


def _extract_gemini_key_from_headers(request: Request) -> str | None:
    """
    Extract BYOK Gemini API key strictly from request headers (never URL/body).
    Supports Authorization: Bearer <KEY> or X-Gemini-Api-Key: <KEY>.
    """
    auth_header = request.headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    alt_header = (request.headers.get("x-gemini-api-key") or "").strip()
    return alt_header or None


@asynccontextmanager
async def lifespan(_app: Starlette):
    ensure_directories()
    try:
        load_system_wide_prompt()
        print("[PRAKRITI RAG] Global system prompt verified (system-wide-prompt.txt).")
    except SystemPromptUnavailableError as exc:
        print(f"[PRAKRITI RAG] WARNING: {exc}")

    try:
        summary = await asyncio.to_thread(sync_knowledge_base)
        print(
            f"[PRAKRITI RAG] Shared knowledge_base synced ({KNOWLEDGE_BASE_DIR}): "
            f"{summary['total_files']} reference file(s), {len(summary['indexed'])} newly indexed."
        )
        print(f"[PRAKRITI RAG] User chat_documents folder & DB ready ({CHAT_DOCS_DIR})")
    except Exception as exc:
        print(f"[PRAKRITI RAG] Startup sync warning (ensure Ollama is running): {exc}")
    yield


async def health_endpoint(request: Request) -> JSONResponse:
    user_id = _extract_user_id(request)
    prompt_ready = False
    try:
        load_system_wide_prompt()
        prompt_ready = True
    except SystemPromptUnavailableError:
        prompt_ready = False

    try:
        kb_docs = await asyncio.to_thread(list_knowledge_base_documents)
        chat_docs = await asyncio.to_thread(list_chat_documents, user_id)
        return JSONResponse(
            {
                "status": "ok" if prompt_ready else "degraded",
                "system_prompt_ready": prompt_ready,
                "providers": sorted(SUPPORTED_PROVIDERS),
                "llm_model": LLM_MODEL,
                "gemini_model": GEMINI_MODEL,
                "embed_model": EMBED_MODEL,
                "knowledge_base_dir": str(KNOWLEDGE_BASE_DIR),
                "chat_documents_dir": str(CHAT_DOCS_DIR),
                "knowledge_base_documents_count": len(kb_docs),
                "chat_documents_count": len(chat_docs),
            },
            status_code=200 if prompt_ready else 503,
        )
    except Exception:
        return JSONResponse(
            {
                "status": "degraded",
                "system_prompt_ready": prompt_ready,
                "llm_model": LLM_MODEL,
                "gemini_model": GEMINI_MODEL,
                "embed_model": EMBED_MODEL,
                "error": "Service health check failed.",
            },
            status_code=500,
        )


async def documents_endpoint(request: Request) -> JSONResponse:
    user_id = _extract_user_id(request)
    try:
        chat_docs = await asyncio.to_thread(list_chat_documents, user_id)
        kb_docs = await asyncio.to_thread(list_knowledge_base_documents)
        return JSONResponse(
            {
                "documents": chat_docs,
                "chat_documents": chat_docs,
                "knowledge_base_documents": kb_docs,
            }
        )
    except Exception:
        return JSONResponse({"message": "Failed to list documents."}, status_code=500)


async def sync_endpoint(_request: Request) -> JSONResponse:
    try:
        summary = await asyncio.to_thread(sync_knowledge_base)
        kb_docs = await asyncio.to_thread(list_knowledge_base_documents)
        return JSONResponse({"summary": summary, "knowledge_base_documents": kb_docs})
    except Exception:
        return JSONResponse({"message": "Sync failed."}, status_code=500)


async def upload_endpoint(request: Request) -> JSONResponse:
    """
    User chat document upload endpoint.
    Processes .pdf, .txt, or .docx files and stores only successfully processed
    files inside rag-pipline/chat_documents/ and its database.
    """
    try:
        form = await request.form()
        user_id = str(form.get("user_id") or _extract_user_id(request)).strip() or "default"
        upload_items = form.getlist("files") or form.getlist("file")
        if not upload_items:
            return JSONResponse(
                {"message": "No file provided. Upload a .pdf, .txt, or .docx document."},
                status_code=400,
            )

        uploaded_results: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for item in upload_items:
            filename = getattr(item, "filename", None)
            if not filename:
                continue
            raw_bytes = await item.read()
            try:
                res = await asyncio.to_thread(
                    process_and_store_chat_document,
                    filename,
                    raw_bytes,
                    user_id,
                )
                uploaded_results.append(res)
            except Exception as exc:
                errors.append({"filename": filename, "error": str(exc)})

        if not uploaded_results and errors:
            return JSONResponse(
                {
                    "message": errors[0]["error"],
                    "uploaded": [],
                    "errors": errors,
                },
                status_code=400,
            )

        chat_docs = await asyncio.to_thread(list_chat_documents, user_id)
        kb_docs = await asyncio.to_thread(list_knowledge_base_documents)
        return JSONResponse(
            {
                "message": f"Processed and stored {len(uploaded_results)} document(s) in chat_documents.",
                "uploaded": uploaded_results,
                "errors": errors,
                "documents": chat_docs,
                "chat_documents": chat_docs,
                "knowledge_base_documents": kb_docs,
            },
            status_code=201,
        )
    except Exception:
        return JSONResponse({"message": "Document upload failed."}, status_code=500)


async def admin_kb_upload_endpoint(request: Request) -> JSONResponse:
    """
    Admin-only upload endpoint for reference documents in rag-pipline/knowledge_base/.
    Requires X-Admin-Key matching RAG_ADMIN_KEY environment variable.
    """
    provided_key = (request.headers.get("x-admin-key") or "").strip()
    if not RAG_ADMIN_KEY or not hmac.compare_digest(provided_key, RAG_ADMIN_KEY):
        return JSONResponse(
            {
                "message": "Forbidden: only admins can upload documents to knowledge_base."
            },
            status_code=403,
        )

    try:
        form = await request.form()
        upload_items = form.getlist("files") or form.getlist("file")
        if not upload_items:
            return JSONResponse(
                {"message": "No file provided. Upload a .pdf, .txt, or .docx document."},
                status_code=400,
            )

        uploaded_results: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for item in upload_items:
            filename = getattr(item, "filename", None)
            if not filename:
                continue
            raw_bytes = await item.read()
            try:
                res = await asyncio.to_thread(
                    ingest_admin_knowledge_base_file,
                    filename,
                    raw_bytes,
                )
                uploaded_results.append(res)
            except Exception as exc:
                errors.append({"filename": filename, "error": str(exc)})

        if not uploaded_results and errors:
            return JSONResponse(
                {"message": errors[0]["error"], "uploaded": [], "errors": errors},
                status_code=400,
            )

        kb_docs = await asyncio.to_thread(list_knowledge_base_documents)
        return JSONResponse(
            {
                "message": f"Indexed {len(uploaded_results)} document(s) into knowledge_base.",
                "uploaded": uploaded_results,
                "errors": errors,
                "knowledge_base_documents": kb_docs,
            },
            status_code=201,
        )
    except Exception:
        return JSONResponse({"message": "Admin upload failed."}, status_code=500)


async def delete_document_endpoint(request: Request) -> JSONResponse:
    filename = request.path_params.get("filename", "")
    user_id = _extract_user_id(request)
    try:
        removed = await asyncio.to_thread(delete_chat_document, filename, user_id)
        if not removed:
            return JSONResponse({"message": "Document not found in chat_documents."}, status_code=404)
        chat_docs = await asyncio.to_thread(list_chat_documents, user_id)
        return JSONResponse(
            {
                "message": f"Deleted '{filename}' from chat_documents.",
                "documents": chat_docs,
                "chat_documents": chat_docs,
            }
        )
    except ValueError as exc:
        return JSONResponse({"message": str(exc)}, status_code=400)
    except Exception:
        return JSONResponse({"message": "Failed to delete document."}, status_code=500)


async def query_endpoint(request: Request) -> JSONResponse:
    raw_body = await request.body()
    if len(raw_body) > MAX_QUERY_BODY_BYTES:
        return JSONResponse({"message": "Request payload too large."}, status_code=413)

    try:
        import json
        payload = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return JSONResponse({"message": "Invalid JSON body."}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"message": "Invalid JSON object."}, status_code=400)

    user_id = str(payload.get("user_id") or _extract_user_id(request)).strip() or "default"
    client_host = request.client.host if request.client else "unknown"
    if not _check_rate_limit(f"{user_id}:{client_host}"):
        return JSONResponse(
            {"message": "Rate limit exceeded. Please wait before sending more requests."},
            status_code=429,
            headers={"Retry-After": str(RATE_LIMIT_WINDOW_SECONDS)},
        )

    query = str(payload.get("query") or "").strip()
    if not query:
        return JSONResponse({"message": "Query cannot be empty."}, status_code=400)
    if len(query) > MAX_QUERY_CHARS:
        return JSONResponse({"message": "Query exceeds maximum allowed length."}, status_code=400)

    provider = str(payload.get("provider") or "local").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        return JSONResponse(
            {"message": "Invalid provider. Choose 'local' or 'gemini'."},
            status_code=400,
        )

    factory_name = str(payload.get("factory_name") or "").strip()
    history = payload.get("history")
    if not isinstance(history, list):
        history = []

    try:
        top_k = max(1, min(10, int(payload.get("top_k", 5))))
    except (TypeError, ValueError):
        top_k = 5

    gemini_api_key: str | None = None
    if provider == "gemini":
        gemini_api_key = _extract_gemini_key_from_headers(request)
        if not gemini_api_key:
            return JSONResponse(
                {"message": "Gemini API key is required when using Google Gemini."},
                status_code=401,
            )

    try:
        result = await asyncio.to_thread(
            generate_rag_answer,
            query,
            provider,
            gemini_api_key,
            user_id,
            factory_name,
            history,
            top_k,
        )
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except SystemPromptUnavailableError:
        return JSONResponse(
            {"message": "Global system prompt unavailable."},
            status_code=503,
            headers={"Cache-Control": "no-store"},
        )
    except ProviderValidationError as exc:
        status = 401 if "API key" in str(exc) else 400
        return JSONResponse(
            {"message": str(exc)},
            status_code=status,
            headers={"Cache-Control": "no-store"},
        )
    except ProviderGenerationError as exc:
        return JSONResponse(
            {"message": exc.public_message},
            status_code=exc.status_code,
            headers={"Cache-Control": "no-store"},
        )
    except Exception:
        return JSONResponse(
            {"message": "Generation failed."},
            status_code=500,
            headers={"Cache-Control": "no-store"},
        )
    finally:
        gemini_api_key = None


routes = [
    Route("/health", health_endpoint, methods=["GET"]),
    Route("/documents", documents_endpoint, methods=["GET"]),
    Route("/documents/{filename:path}", delete_document_endpoint, methods=["DELETE"]),
    Route("/sync", sync_endpoint, methods=["POST"]),
    Route("/upload", upload_endpoint, methods=["POST"]),
    Route("/admin/knowledge-base/upload", admin_kb_upload_endpoint, methods=["POST"]),
    Route("/query", query_endpoint, methods=["POST"]),
]

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=RAG_CORS_ORIGINS,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Gemini-Api-Key", "X-User-Id", "X-Admin-Key"],
    )
]

app = Starlette(routes=routes, middleware=middleware, lifespan=lifespan)


if __name__ == "__main__":
    print(f"Starting PRAKRITI RAG pipeline server at http://{RAG_HOST}:{RAG_PORT}")
    print(f"Providers: local ({LLM_MODEL}) | gemini ({GEMINI_MODEL}, BYOK)")
    print(f"Shared knowledge base: {KNOWLEDGE_BASE_DIR}")
    print(f"User chat documents & DB: {CHAT_DOCS_DIR}")
    uvicorn.run(app, host=RAG_HOST, port=RAG_PORT)
