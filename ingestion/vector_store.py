
"""
Vector store management using ChromaDB.

Responsibilities:
1. Initialize a persistent ChromaDB vector store.
2. Configure cosine distance as the collection's distance metric.
3. Store document chunks with stable IDs.
4. Validate that an existing collection uses cosine distance.

Important:
ChromaDB's distance metric is fixed when a collection is created.
An existing collection created with L2 distance must be deleted and
re-created before cosine distance can be used.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from ingestion.text_chunker import CHUNK_SIZE, validate_chunk_size


# ---------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env", override=True)

CHROMA_DIR = Path(
    os.getenv("CHROMA_DIR", "data/chroma_db")
)

if not CHROMA_DIR.is_absolute():
    CHROMA_DIR = PROJECT_ROOT / CHROMA_DIR

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME",
    "rag_documents"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

DISTANCE_METRIC = "cosine"


# ---------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------

def get_embedding_function() -> HuggingFaceEmbeddings:
    """
    Initialize the HuggingFace embedding model.

    The same model and configuration must be used during ingestion
    and retrieval.
    """

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": EMBEDDING_DEVICE
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )


# ---------------------------------------------------------------------
# Vector store initialization
# ---------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """
    Initialize and return the persistent ChromaDB vector store.

    New collections are created with cosine distance.

    Existing collections are checked to ensure that they already
    use cosine distance. An existing L2 collection is not modified
    automatically.
    """

    CHROMA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    embedding_function = get_embedding_function()

    # Fail early if chunks are longer than the model can read.
    model_limit = getattr(
        getattr(embedding_function, "_client", None),
        "max_seq_length",
        None
    )
    if model_limit:
        validate_chunk_size(CHUNK_SIZE, model_limit)

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_function,
        persist_directory=str(CHROMA_DIR),
        collection_metadata={
            "hnsw:space": DISTANCE_METRIC
        }
    )

    # Validate the actual collection configuration.
    collection_metadata = (
        vector_store._collection.metadata or {}
    )

    actual_metric = collection_metadata.get("hnsw:space")

    if actual_metric != DISTANCE_METRIC:
        raise ValueError(
            f"ChromaDB collection '{COLLECTION_NAME}' "
            f"uses '{actual_metric or 'default (L2)'}' distance. "
            f"Expected '{DISTANCE_METRIC}'. "
            "Delete the existing collection and re-run ingestion "
            "to create it with cosine distance."
        )

    return vector_store


# ---------------------------------------------------------------------
# Document storage
# ---------------------------------------------------------------------

def generate_document_id(document: Document) -> str:
    """
    Readable, stable ID for a chunk: '<doc_id>::<chunk number>',
    e.g. 'hr/leave.pdf::3'. doc_id comes from document_loader.py.
    """

    return f"{document.metadata['doc_id']}::{document.metadata['chunk_id']}"


def store_chunks(
    chunks: List[Document]
) -> Optional[Chroma]:
    """
    Store document chunks and their embeddings in ChromaDB.

    Args:
        chunks: List of LangChain Document objects.

    Returns:
        Initialized Chroma vector store, or None if no chunks
        were supplied.
    """

    if not chunks:
        print("No document chunks available for storage.")
        return None

    vector_store = get_vector_store()

    document_ids = [
        generate_document_id(chunk)
        for chunk in chunks
    ]

    vector_store.add_documents(
        documents=chunks,
        ids=document_ids
    )

    print(
        f"Successfully stored {len(chunks)} chunks "
        f"in ChromaDB collection '{COLLECTION_NAME}'."
    )

    return vector_store


# ---------------------------------------------------------------------
# Vector store information
# ---------------------------------------------------------------------

def get_collection_count() -> int:
    """
    Return the number of records currently stored in the collection.
    """

    vector_store = get_vector_store()

    return vector_store._collection.count()


def get_ingested_doc_ids() -> dict:
    """Which files are already in ChromaDB: {doc_id: number_of_chunks}."""

    records = get_vector_store().get(include=["metadatas"])

    counts = {}

    for metadata in records["metadatas"]:
        doc_id = (metadata or {}).get("doc_id")
        if doc_id:
            counts[doc_id] = counts.get(doc_id, 0) + 1

    return counts


def get_ingested_hashes() -> dict:
    """
    Content hash recorded for each ingested file: {doc_id: content_hash}.

    The hash is None for files ingested before hashes were stored.
    """

    records = get_vector_store().get(include=["metadatas"])

    hashes = {}

    for metadata in records["metadatas"]:
        metadata = metadata or {}
        doc_id = metadata.get("doc_id")
        if doc_id and doc_id not in hashes:
            hashes[doc_id] = metadata.get("content_hash")

    return hashes
