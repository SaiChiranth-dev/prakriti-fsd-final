# -*- coding: utf-8 -*-
"""
PRAKRITI Dual-Store RAG Vector & Document Manager
1. Shared Global System Prompt (rag-pipline/knowledge_base/system-wide-prompt.txt):
   Authoritative system-level instructions loaded directly for Google Gemini.
   Excluded from vector chunking/retrieval so uploaded papers cannot override it.
2. Shared Knowledge Base Documents (rag-pipline/knowledge_base/):
   Research papers and reference documents indexed in rag-pipline/chroma_db/
   using ChromaDB's built-in ONNX MiniLM-L6-v2 embeddings.
3. User Chat Documents (rag-pipline/chat_documents/):
   User-uploaded .pdf, .txt, .docx files processed first, then persisted alongside
   an SQLite metadata database (chat_documents.db) and ChromaDB (chat_documents/chroma_db/)
   storing only successfully processed files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent

# 1. Shared Knowledge Base & Authoritative Global System Prompt
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
SYSTEM_WIDE_PROMPT_FILENAME = "system-wide-prompt.txt"
SYSTEM_WIDE_PROMPT_PATH = KNOWLEDGE_BASE_DIR / SYSTEM_WIDE_PROMPT_FILENAME

KB_CHROMA_DIR = BASE_DIR / "chroma_db"
KB_MANIFEST_PATH = KB_CHROMA_DIR / "manifest_v2.json"
KB_COLLECTION_NAME = "prakriti_general_instructions_v2"

# 2. User-uploaded chat documents folder & database (processed files only)
CHAT_DOCS_DIR = BASE_DIR / "chat_documents"
CHAT_DB_PATH = CHAT_DOCS_DIR / "chat_documents.db"
CHAT_CHROMA_DIR = CHAT_DOCS_DIR / "chroma_db"
CHAT_COLLECTION_NAME = "prakriti_chat_documents_v2"

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}

EMBED_MODEL = os.getenv("PRAKRITI_EMBED_MODEL", "all-MiniLM-L6-v2")

_kb_lock = threading.Lock()
_chat_lock = threading.Lock()
_prompt_lock = threading.Lock()

_kb_client: chromadb.PersistentClient | None = None
_chat_client: chromadb.PersistentClient | None = None
_embeddings: "_ChromaLocalEmbeddings | None" = None
_prompt_cache: dict[str, Any] = {
    "mtime_ns": None,
    "size": None,
    "content": None,
}


class SystemPromptUnavailableError(RuntimeError):
    """Raised when system-wide-prompt.txt is missing, unreadable, or empty."""


def ensure_directories() -> None:
    """Create knowledge_base, chroma_db, and chat_documents directories and SQLite DB."""
    KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
    KB_CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    CHAT_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    CHAT_CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    _init_chat_sqlite()


def _init_chat_sqlite() -> None:
    with sqlite3.connect(str(CHAT_DB_PATH)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS processed_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                chunks_count INTEGER NOT NULL,
                characters INTEGER NOT NULL,
                size INTEGER NOT NULL,
                processed_at TEXT NOT NULL,
                UNIQUE(user_id, filename)
            )
            """
        )
        conn.commit()


def load_system_wide_prompt(force_reload: bool = False) -> str:
    """
    Load the authoritative global system prompt from
    rag-pipline/knowledge_base/system-wide-prompt.txt.

    Uses mtime_ns + size caching to avoid unnecessary repeated disk reads while
    automatically picking up modifications on the next request.
    Raises SystemPromptUnavailableError explicitly if missing, unreadable, or empty.
    """
    with _prompt_lock:
        prompt_path = SYSTEM_WIDE_PROMPT_PATH.resolve()
        try:
            if not prompt_path.exists() or not prompt_path.is_file():
                _prompt_cache.update({"mtime_ns": None, "size": None, "content": None})
                raise SystemPromptUnavailableError("Global system prompt unavailable.")
            stat = prompt_path.stat()
        except SystemPromptUnavailableError:
            raise
        except OSError as exc:
            _prompt_cache.update({"mtime_ns": None, "size": None, "content": None})
            raise SystemPromptUnavailableError("Global system prompt unavailable.") from exc

        if (
            not force_reload
            and _prompt_cache["content"] is not None
            and _prompt_cache["mtime_ns"] == stat.st_mtime_ns
            and _prompt_cache["size"] == stat.st_size
        ):
            return _prompt_cache["content"]

        try:
            raw_text = prompt_path.read_text(encoding="utf-8-sig").strip()
        except OSError as exc:
            _prompt_cache.update({"mtime_ns": None, "size": None, "content": None})
            raise SystemPromptUnavailableError("Global system prompt unavailable.") from exc
        except UnicodeDecodeError as exc:
            _prompt_cache.update({"mtime_ns": None, "size": None, "content": None})
            raise SystemPromptUnavailableError("Global system prompt unavailable.") from exc

        if not raw_text:
            _prompt_cache.update({"mtime_ns": None, "size": None, "content": None})
            raise SystemPromptUnavailableError("Global system prompt unavailable.")

        _prompt_cache["mtime_ns"] = stat.st_mtime_ns
        _prompt_cache["size"] = stat.st_size
        _prompt_cache["content"] = raw_text
        return raw_text


def clear_system_prompt_cache() -> None:
    """Clear the cached system-wide prompt so the next call reads from disk."""
    with _prompt_lock:
        _prompt_cache.update({"mtime_ns": None, "size": None, "content": None})


class _ChromaLocalEmbeddings:
    """Thin adapter around ChromaDB's built-in DefaultEmbeddingFunction (no Ollama required)."""

    def __init__(self) -> None:
        self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._ef(texts)
        return [[float(x) for x in vec] for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        vectors = self._ef([text])
        return [float(x) for x in vectors[0]]


def get_embeddings() -> _ChromaLocalEmbeddings:
    """Return a singleton built-in ChromaDB embedding instance."""
    global _embeddings
    if _embeddings is None:
        _embeddings = _ChromaLocalEmbeddings()
    return _embeddings


def get_kb_collection():
    """Return the ChromaDB collection for shared knowledge-base research documents."""
    global _kb_client
    ensure_directories()
    if _kb_client is None:
        _kb_client = chromadb.PersistentClient(path=str(KB_CHROMA_DIR))
    return _kb_client.get_or_create_collection(
        name=KB_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def get_chat_collection():
    """Return the ChromaDB collection inside chat_documents/ for processed user uploads."""
    global _chat_client
    ensure_directories()
    if _chat_client is None:
        _chat_client = chromadb.PersistentClient(path=str(CHAT_CHROMA_DIR))
    return _chat_client.get_or_create_collection(
        name=CHAT_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename and verify its extension."""
    clean_name = Path(filename or "").name.strip()
    clean_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", clean_name)
    if not clean_name:
        raise ValueError("Invalid filename.")

    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Only .pdf, .txt, and .docx files are supported."
        )
    return clean_name


def sanitize_user_id(user_id: str | None) -> str:
    """Sanitize user identifier for folder and database scoping."""
    raw = str(user_id or "default").strip()
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)
    return cleaned or "default"


def _bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_kb_manifest() -> dict[str, dict[str, Any]]:
    if not KB_MANIFEST_PATH.exists():
        return {}
    try:
        data = json.loads(KB_MANIFEST_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_kb_manifest(manifest: dict[str, dict[str, Any]]) -> None:
    ensure_directories()
    KB_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def extract_text_from_file(file_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """
    Extract text from .pdf, .txt, or .docx files.
    Returns (full_text, page_sections).
    """
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension: {ext}")

    sections: list[dict[str, Any]] = []

    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append({"text": text, "page": idx})

    elif ext == ".docx":
        doc = DocxDocument(str(file_path))
        parts: list[str] = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                parts.append(text)
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                row_text = " | ".join(c for c in cells if c)
                if row_text:
                    parts.append(row_text)
        combined = "\n\n".join(parts).strip()
        if combined:
            sections.append({"text": combined, "page": None})

    elif ext == ".txt":
        raw_bytes = file_path.read_bytes()
        text = ""
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                text = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        text = text.strip()
        if text:
            sections.append({"text": text, "page": None})

    full_text = "\n\n".join(sec["text"] for sec in sections).strip()
    if not full_text:
        raise ValueError(
            f"No readable text could be extracted from '{file_path.name}'."
        )
    return full_text, sections


def _split_into_chunks(
    filename: str,
    sections: list[dict[str, Any]],
    extra_meta: dict[str, Any] | None = None,
    id_prefix: str = "",
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []

    prefix = f"{id_prefix}::" if id_prefix else ""
    chunk_counter = 0

    for sec in sections:
        chunks = splitter.split_text(sec["text"])
        for chunk in chunks:
            cleaned = chunk.strip()
            if not cleaned:
                continue
            meta: dict[str, Any] = {
                "source": filename,
                "chunk_index": chunk_counter,
                **(extra_meta or {}),
            }
            if sec["page"] is not None:
                meta["page"] = sec["page"]
            documents.append(cleaned)
            metadatas.append(meta)
            ids.append(f"{prefix}{filename}::chunk_{chunk_counter}")
            chunk_counter += 1

    return documents, metadatas, ids


def _embed_and_add(collection, docs: list[str], metas: list[dict[str, Any]], ids: list[str]) -> None:
    embedder = get_embeddings()
    batch_size = 32
    for start in range(0, len(docs), batch_size):
        end = start + batch_size
        batch_docs = docs[start:end]
        batch_metas = metas[start:end]
        batch_ids = ids[start:end]
        batch_embeddings = embedder.embed_documents(batch_docs)
        collection.add(
            ids=batch_ids,
            embeddings=batch_embeddings,
            documents=batch_docs,
            metadatas=batch_metas,
        )


# ==============================================================================
# 1. SHARED KNOWLEDGE BASE DOCUMENTS (Research Papers & Reference Docs)
#    Note: system-wide-prompt.txt is explicitly excluded from vector chunking
#    and loaded directly as trusted system instructions via load_system_wide_prompt().
# ==============================================================================

def _is_kb_reference_file(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and path.name.lower() != SYSTEM_WIDE_PROMPT_FILENAME
    )


def _index_kb_file(file_path: Path, collection) -> dict[str, Any]:
    filename = file_path.name
    full_text, sections = extract_text_from_file(file_path)
    docs, metas, ids = _split_into_chunks(
        filename,
        sections,
        extra_meta={"store": "knowledge_base"},
        id_prefix="kb",
    )
    if not docs:
        raise ValueError(f"Document '{filename}' produced zero text chunks.")

    collection.delete(where={"source": filename})
    _embed_and_add(collection, docs, metas, ids)

    stat = file_path.stat()
    return {
        "sha256": _file_sha256(file_path),
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
        "chunks": len(docs),
        "characters": len(full_text),
    }


def sync_knowledge_base(force: bool = False) -> dict[str, Any]:
    """
    Sync research papers & reference documents in rag-pipline/knowledge_base/
    with ChromaDB (excluding system-wide-prompt.txt).
    """
    with _kb_lock:
        ensure_directories()
        collection = get_kb_collection()
        manifest = {} if force else _load_kb_manifest()

        disk_files = {
            p.name: p
            for p in sorted(KNOWLEDGE_BASE_DIR.iterdir())
            if _is_kb_reference_file(p)
        }

        added_or_updated: list[str] = []
        removed: list[str] = []
        errors: dict[str, str] = {}

        for existing_name in list(manifest.keys()):
            if existing_name not in disk_files:
                collection.delete(where={"source": existing_name})
                del manifest[existing_name]
                removed.append(existing_name)

        for filename, path in disk_files.items():
            stat = path.stat()
            prev = manifest.get(filename)

            if (
                not force
                and prev is not None
                and prev.get("mtime_ns") == stat.st_mtime_ns
                and prev.get("size") == stat.st_size
            ):
                continue

            file_hash = _file_sha256(path)
            if not force and prev is not None and prev.get("sha256") == file_hash:
                prev["mtime_ns"] = stat.st_mtime_ns
                prev["size"] = stat.st_size
                manifest[filename] = prev
                continue

            try:
                manifest[filename] = _index_kb_file(path, collection)
                added_or_updated.append(filename)
            except Exception as exc:
                errors[filename] = str(exc)

        if added_or_updated or removed or force:
            _save_kb_manifest(manifest)

        return {
            "total_files": len(disk_files),
            "indexed": added_or_updated,
            "removed": removed,
            "errors": errors,
        }


def ingest_admin_knowledge_base_file(filename: str, content: bytes) -> dict[str, Any]:
    """Admin-only upload of research/reference documents into rag-pipline/knowledge_base/."""
    clean_name = sanitize_filename(filename)
    if clean_name.lower() == SYSTEM_WIDE_PROMPT_FILENAME:
        raise ValueError(
            f"'{SYSTEM_WIDE_PROMPT_FILENAME}' cannot be overwritten via document upload."
        )
    if not content:
        raise ValueError("Uploaded file is empty.")

    with _kb_lock:
        ensure_directories()
        dest_path = KNOWLEDGE_BASE_DIR / clean_name
        dest_path.write_bytes(content)

        collection = get_kb_collection()
        manifest = _load_kb_manifest()
        try:
            entry = _index_kb_file(dest_path, collection)
        except Exception:
            if clean_name not in manifest and dest_path.exists():
                dest_path.unlink(missing_ok=True)
            raise

        manifest[clean_name] = entry
        _save_kb_manifest(manifest)
        return {
            "filename": clean_name,
            "chunks_added": entry["chunks"],
            "characters": entry["characters"],
            "size": entry["size"],
        }


def list_knowledge_base_documents() -> list[dict[str, Any]]:
    """
    Return metadata for indexed knowledge-base documents (research papers/guides).
    Never exposes system-wide-prompt.txt.
    """
    sync_knowledge_base()
    manifest = _load_kb_manifest()
    return [
        {
            "filename": name,
            "chunks": info.get("chunks", 0),
            "characters": info.get("characters", 0),
            "size": info.get("size", 0),
        }
        for name, info in sorted(manifest.items())
        if name.lower() != SYSTEM_WIDE_PROMPT_FILENAME
    ]


def retrieve_knowledge_base_documents(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """
    Retrieve the top_k most relevant excerpts from research papers and reference
    documents in knowledge_base/ using vector similarity search.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    sync_knowledge_base()
    collection = get_kb_collection()
    count = collection.count()
    if count == 0:
        return []

    embedder = get_embeddings()
    query_embedding = embedder.embed_query(clean_query)
    n_results = min(max(1, top_k), count)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    return [
        {
            "source": (meta or {}).get("source", "unknown"),
            "page": (meta or {}).get("page"),
            "chunk_index": (meta or {}).get("chunk_index", 0),
            "content": doc_text,
            "distance": round(float(dist), 4) if dist is not None else None,
        }
        for doc_text, meta, dist in zip(docs, metas, distances)
    ]


# Backwards-compatible alias
def get_general_instructions(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    return retrieve_knowledge_base_documents(query, top_k=top_k)


# ==============================================================================
# 2. USER CHAT DOCUMENTS (rag-pipline/chat_documents/ + SQLite & ChromaDB)
# ==============================================================================

def _user_chat_dir(user_id: str) -> Path:
    safe_uid = sanitize_user_id(user_id)
    return CHAT_DOCS_DIR if safe_uid == "default" else CHAT_DOCS_DIR / safe_uid


def process_and_store_chat_document(
    filename: str,
    content: bytes,
    user_id: str | None = "default",
) -> dict[str, Any]:
    """
    Process a user-uploaded document (.pdf, .txt, .docx) first in a temporary folder.
    Only if parsing, chunking, and embedding succeed is the file saved inside
    rag-pipline/chat_documents/ and recorded in chat_documents.db & ChromaDB.
    """
    clean_name = sanitize_filename(filename)
    if not content:
        raise ValueError("Uploaded file is empty.")

    safe_uid = sanitize_user_id(user_id)

    with _chat_lock:
        ensure_directories()

        # Step 1: Process in temp directory so failed/unprocessed files never enter chat_documents/
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / clean_name
            tmp_path.write_bytes(content)

            full_text, sections = extract_text_from_file(tmp_path)
            docs, metas, ids = _split_into_chunks(
                clean_name,
                sections,
                extra_meta={"user_id": safe_uid, "store": "chat_documents"},
                id_prefix=f"chat::{safe_uid}",
            )
            if not docs:
                raise ValueError(f"Document '{clean_name}' produced zero text chunks.")

            # Step 2: Embed & store chunks in chat_documents/chroma_db/
            collection = get_chat_collection()
            collection.delete(where={"$and": [{"user_id": safe_uid}, {"source": clean_name}]})

            embedder = get_embeddings()
            batch_size = 32
            try:
                for start in range(0, len(docs), batch_size):
                    end = start + batch_size
                    batch_docs = docs[start:end]
                    batch_metas = metas[start:end]
                    batch_ids = ids[start:end]
                    batch_embeddings = embedder.embed_documents(batch_docs)
                    collection.add(
                        ids=batch_ids,
                        embeddings=batch_embeddings,
                        documents=batch_docs,
                        metadatas=batch_metas,
                    )
            except Exception:
                collection.delete(where={"$and": [{"user_id": safe_uid}, {"source": clean_name}]})
                raise

        # Step 3: Persist only the successfully processed file in chat_documents/ & SQLite DB
        target_dir = _user_chat_dir(safe_uid)
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_path = target_dir / clean_name
        dest_path.write_bytes(content)

        rel_path = str(dest_path.relative_to(CHAT_DOCS_DIR))
        file_hash = _bytes_sha256(content)
        processed_at = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(str(CHAT_DB_PATH)) as conn:
            conn.execute(
                """
                INSERT INTO processed_files
                    (user_id, filename, stored_path, sha256, chunks_count, characters, size, processed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, filename) DO UPDATE SET
                    stored_path = excluded.stored_path,
                    sha256 = excluded.sha256,
                    chunks_count = excluded.chunks_count,
                    characters = excluded.characters,
                    size = excluded.size,
                    processed_at = excluded.processed_at
                """,
                (
                    safe_uid,
                    clean_name,
                    rel_path,
                    file_hash,
                    len(docs),
                    len(full_text),
                    len(content),
                    processed_at,
                ),
            )
            conn.commit()

        return {
            "filename": clean_name,
            "user_id": safe_uid,
            "chunks_added": len(docs),
            "characters": len(full_text),
            "size": len(content),
            "processed_at": processed_at,
        }


def list_chat_documents(user_id: str | None = "default") -> list[dict[str, Any]]:
    """List only processed files stored in rag-pipline/chat_documents/chat_documents.db."""
    ensure_directories()
    safe_uid = sanitize_user_id(user_id)
    with sqlite3.connect(str(CHAT_DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT filename, chunks_count, characters, size, processed_at
            FROM processed_files
            WHERE user_id = ?
            ORDER BY processed_at DESC, filename ASC
            """,
            (safe_uid,),
        ).fetchall()

    return [
        {
            "filename": row["filename"],
            "chunks": row["chunks_count"],
            "characters": row["characters"],
            "size": row["size"],
            "processed_at": row["processed_at"],
        }
        for row in rows
    ]


def delete_chat_document(filename: str, user_id: str | None = "default") -> bool:
    """Remove a processed user document from chat_documents/, SQLite DB, and ChromaDB."""
    clean_name = sanitize_filename(filename)
    safe_uid = sanitize_user_id(user_id)

    with _chat_lock:
        ensure_directories()
        collection = get_chat_collection()
        collection.delete(where={"$and": [{"user_id": safe_uid}, {"source": clean_name}]})

        with sqlite3.connect(str(CHAT_DB_PATH)) as conn:
            row = conn.execute(
                "SELECT stored_path FROM processed_files WHERE user_id = ? AND filename = ?",
                (safe_uid, clean_name),
            ).fetchone()
            conn.execute(
                "DELETE FROM processed_files WHERE user_id = ? AND filename = ?",
                (safe_uid, clean_name),
            )
            conn.commit()

        target = _user_chat_dir(safe_uid) / clean_name
        existed = row is not None or target.exists()
        if target.exists():
            target.unlink()
        if row and row[0]:
            recorded = CHAT_DOCS_DIR / row[0]
            if recorded.exists():
                recorded.unlink()

        return existed


def _backfill_user_chat_collection(safe_uid: str) -> int:
    """Re-index any existing on-disk processed files into the v2 ChromaDB collection."""
    with sqlite3.connect(str(CHAT_DB_PATH)) as conn:
        rows = conn.execute(
            "SELECT filename, stored_path FROM processed_files WHERE user_id = ?",
            (safe_uid,),
        ).fetchall()

    if not rows:
        return 0

    for filename, stored_path in rows:
        disk_path = CHAT_DOCS_DIR / stored_path
        if not disk_path.is_file():
            continue
        try:
            process_and_store_chat_document(filename, disk_path.read_bytes(), safe_uid)
        except Exception:
            continue

    collection = get_chat_collection()
    user_records = collection.get(where={"user_id": safe_uid}, include=[])
    return len(user_records.get("ids") or [])


def retrieve_chat_documents(
    query: str,
    user_id: str | None = "default",
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve the top_k most relevant chunks from the user's processed chat_documents."""
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    ensure_directories()
    safe_uid = sanitize_user_id(user_id)
    collection = get_chat_collection()

    user_records = collection.get(where={"user_id": safe_uid}, include=[])
    matching_count = len(user_records.get("ids") or [])
    if matching_count == 0:
        matching_count = _backfill_user_chat_collection(safe_uid)
        if matching_count == 0:
            return []

    embedder = get_embeddings()
    query_embedding = embedder.embed_query(clean_query)
    n_results = min(max(1, top_k), matching_count)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where={"user_id": safe_uid},
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return [
        {
            "source": (meta or {}).get("source", "unknown"),
            "page": (meta or {}).get("page"),
            "chunk_index": (meta or {}).get("chunk_index", 0),
            "content": doc_text,
            "distance": round(float(dist), 4) if dist is not None else None,
        }
        for doc_text, meta, dist in zip(docs, metas, distances)
    ]


def retrieve_shared_rag_context(
    query: str,
    user_id: str | None = "default",
    top_k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """
    Shared retrieval pipeline used identically by all generation providers.
    Returns retrieved excerpts from both:
    - knowledge_base (research papers & reference documents)
    - chat_documents (user-uploaded documents)
    """
    return {
        "knowledge_base_chunks": retrieve_knowledge_base_documents(query, top_k=top_k),
        "chat_document_chunks": retrieve_chat_documents(query, user_id=user_id, top_k=top_k),
    }
