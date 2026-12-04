"""
REST API for the RAG application.

Start (development):  python -m uvicorn app:app --reload
Start (demo/server):  python -m uvicorn app:app
Open in browser:      http://127.0.0.1:8000/docs
"""

from dotenv import load_dotenv

# Read .env BEFORE importing our modules, because they read settings at import time.
load_dotenv(override=True)

from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from auth import require_basic_auth
from generation import generate_answer
from generation.llm import LLMConfigError
from ingestion.document_ops import (
    NotIngestedError,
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


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What is the leave carry-over policy?"])
    top_k: int = Field(5, ge=1, le=20, description="How many reranked chunks to return.")
    candidate_top_k: Optional[int] = Field(
        None, ge=1, le=100,
        description="How many chunks vector search hands to the reranker. Default: RERANK_CANDIDATES. Must be >= top_k.",
    )


class ChunkIn(BaseModel):
    """A chunk to answer from. Same field names as the chunks /retrieve returns,
    so a /retrieve response can be posted to /generate as it is."""

    text: str = Field(..., min_length=1, description="The chunk's text.")
    doc_id: Optional[str] = Field(None, examples=["policies/leave.pdf"])
    file_name: Optional[str] = None
    path: Optional[str] = None
    page_number: Optional[int] = None
    page_source: Optional[str] = None
    reranker_score: Optional[float] = None


class GenerateRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What is the leave carry-over policy?"])
    chunks: list[ChunkIn] = Field(
        default_factory=list,
        description="The context the LLM may use. Empty list = no context.",
    )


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
# Question answering. /query does both steps; /retrieve and /generate
# expose each step on its own (for example to test them separately).
# ---------------------------------------------------------------------

def _chunk_json(source_id: str, document: Document) -> dict:
    """A retrieved chunk as the API returns it from /retrieve."""
    metadata = document.metadata

    def rounded(key):
        value = metadata.get(key)
        return None if value is None else round(float(value), 4)

    return {
        "source_id": source_id,
        "text": document.page_content,
        "doc_id": metadata.get("doc_id"),
        "file_name": metadata.get("file_name"),
        "path": metadata.get("source"),
        "page_number": metadata.get("page_number"),
        "page_source": metadata.get("page_source"),
        "chunk_id": metadata.get("chunk_id"),
        "retrieval_rank": metadata.get("retrieval_rank"),
        "cosine_similarity": rounded("cosine_similarity"),
        "rerank_rank": metadata.get("rerank_rank"),
        "reranker_score": rounded("reranker_score"),
    }


def _sources(documents: list[Document], answer: str) -> list[dict]:
    """Citations for the answer; `cited` says whether the answer used each one."""
    cited = cited_source_ids(answer)

    sources = []
    for number, document in enumerate(documents, start=1):
        source_id = f"S{number}"
        citation = build_citation(source_id, document.metadata)
        citation["cited"] = source_id in cited
        sources.append(citation)

    return sources


def _generate(question: str, documents: list[Document]) -> str:
    try:
        return generate_answer(query=question, documents=documents)
    except LLMConfigError as error:  # server-side config problem (unknown provider, missing key)
        raise HTTPException(status_code=500, detail=str(error))
    except Exception as error:  # LLM call failed (network, quota...)
        raise HTTPException(status_code=502, detail=f"Answer generation failed: {error}")


@app.post("/retrieve")
def retrieve_endpoint(request: RetrieveRequest):
    """Retriever + reranker only: return the best chunks for a question. No LLM is called."""
    try:
        documents = retrieve_documents(
            query=request.question,
            top_k=request.top_k,
            candidate_top_k=request.candidate_top_k,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    return {
        "question": request.question,
        "top_k": request.top_k,
        "chunks": [
            _chunk_json(f"S{number}", document)
            for number, document in enumerate(documents, start=1)
        ],
    }


@app.post("/generate")
def generate_endpoint(request: GenerateRequest):
    """Generator only: answer a question from the chunks you supply. No retrieval is done."""
    documents = []
    for chunk in request.chunks:
        metadata = {
            "doc_id": chunk.doc_id,
            "file_name": chunk.file_name,
            "source": chunk.path,
            "page_number": chunk.page_number,
            "page_source": chunk.page_source,
            "reranker_score": chunk.reranker_score,
        }
        documents.append(
            Document(
                page_content=chunk.text,
                # Chroma-style metadata: leave out what was not supplied.
                metadata={key: value for key, value in metadata.items() if value is not None},
            )
        )

    answer = _generate(request.question, documents)

    return {
        "question": request.question,
        "answer": answer,
        "sources": _sources(documents, answer),
    }


@app.post("/query")
def query_endpoint(request: QueryRequest):
    """Same as asking in main.py: retrieve top chunks, then generate an answer with sources."""
    try:
        documents = retrieve_documents(query=request.question, top_k=request.top_k)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    answer = _generate(request.question, documents)

    return {
        "question": request.question,
        "answer": answer,
        "sources": _sources(documents, answer),
    }
