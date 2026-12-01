"""
REST API for the RAG application.

Start (development):  python -m uvicorn app:app --reload
Start (demo/server):  python -m uvicorn app:app
Open in browser:      http://127.0.0.1:8000/docs
"""

from dotenv import load_dotenv

# Read .env BEFORE importing our modules, because they read settings at import time.
load_dotenv()

import os
from urllib.parse import unquote

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from auth import require_basic_auth
from generation import generate_answer
from generation.llm import LLMConfigError
from ingestion.document_loader import SUPPORTED_EXTENSIONS
from ingestion.document_ops import (
    NotIngestedError,
    _resolve,
    add_document,
    delete_document,
    update_document,
)
from ingestion.initial_load import initial_load
from ingestion.sync import sync_source
from ingestion.vector_store import get_ingested_doc_ids
from retrieval import retrieve_documents
from retrieval.citations import build_citation, cited_source_ids

# Every endpoint requires HTTP Basic auth (see auth.py).
app = FastAPI(title="RAG API", dependencies=[Depends(require_basic_auth)])


# ---------------------------------------------------------------------
# Request shapes (Pydantic): FastAPI checks them and shows them on /docs
# ---------------------------------------------------------------------

class FileRequest(BaseModel):
    file_path: str = Field(
        ...,
        description="Path relative to the docs folder, or a full path inside it. Use / not \\.",
        examples=["folder/file.pdf"],
    )


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What is this document about?"])
    top_k: int = Field(5, ge=1, le=20, description="How many chunks to use for the answer.")


def _to_http_error(error: Exception) -> HTTPException:
    """Map our Python errors to HTTP status codes."""
    if isinstance(error, (FileNotFoundError, NotIngestedError)):
        return HTTPException(status_code=404, detail=str(error))   # doesn't exist
    if isinstance(error, FileExistsError):
        return HTTPException(status_code=409, detail=str(error))   # already there
    return HTTPException(status_code=400, detail=str(error))       # bad input / unreadable file


# ---------------------------------------------------------------------
# Task 1: initial load + list
# ---------------------------------------------------------------------

@app.post("/ingest/initial")
def ingest_initial():
    """Load every supported file in SOURCE_DIR. Files already loaded are skipped."""
    try:
        return initial_load()
    except FileNotFoundError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/ingest/sync")
def ingest_sync(force: bool = Query(False, description="Re-ingest every file, even if unchanged.")):
    """Make the database match the docs folder: add new files, update changed ones, remove deleted ones."""
    try:
        return sync_source(force=force)
    except FileNotFoundError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/documents")
def list_documents():
    """What's in the database right now: {file name: number of chunks}."""
    return get_ingested_doc_ids()


# ---------------------------------------------------------------------
# Tasks 2-4: add / update / delete ONE file
# ---------------------------------------------------------------------

@app.post("/documents", status_code=201)
def add_document_endpoint(request: FileRequest):
    """Ingest ONE new file that is already in the docs folder."""
    try:
        return add_document(request.file_path)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        raise _to_http_error(error)


@app.put("/documents")
def update_document_endpoint(request: FileRequest):
    """Replace a file's chunks with its current content."""
    try:
        return update_document(request.file_path)
    except (ValueError, FileNotFoundError, NotIngestedError) as error:
        raise _to_http_error(error)


@app.delete("/documents")
def delete_document_endpoint(file_path: str = Query(..., examples=["folder/file.pdf"])):
    """Remove all chunks of ONE file from the database (the file itself is not touched)."""
    try:
        return delete_document(file_path)
    except (ValueError, NotIngestedError) as error:
        raise _to_http_error(error)


# ---------------------------------------------------------------------
# Task 5: ask a question -> answer (retrieve + rerank + generate)
# ---------------------------------------------------------------------

@app.post("/query")
def query_endpoint(request: QueryRequest, http_request: Request):
    """Same as asking in main.py: retrieve top chunks, then generate an answer with sources."""
    try:
        documents = retrieve_documents(query=request.question, top_k=request.top_k)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    try:
        answer = generate_answer(query=request.question, documents=documents)
    except LLMConfigError as error:  # server-side config problem (unknown provider, missing key)
        raise HTTPException(status_code=500, detail=str(error))
    except Exception as error:  # LLM call failed (network, quota...)
        raise HTTPException(status_code=502, detail=f"Answer generation failed: {error}")

    # Links point back at this API. PUBLIC_BASE_URL overrides it behind a proxy.
    base_url = os.getenv("PUBLIC_BASE_URL") or str(http_request.base_url)
    cited = cited_source_ids(answer)

    sources = []
    for number, doc in enumerate(documents, start=1):
        source_id = f"S{number}"
        citation = build_citation(source_id, doc.metadata, base_url)
        citation["cited"] = source_id in cited  # True if the answer used it
        sources.append(citation)

    return {"question": request.question, "answer": answer, "sources": sources}


# ---------------------------------------------------------------------
# Source files (targets of the citation links)
# ---------------------------------------------------------------------

@app.get("/files/{doc_id:path}")
def get_source_file(doc_id: str):
    """Open a source document. PDFs open in the browser; add #page=N to jump to a page."""
    try:
        path = _resolve(unquote(doc_id))  # rejects anything outside the docs folder
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS or not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {doc_id}")

    return FileResponse(path, filename=path.name, content_disposition_type="inline")
