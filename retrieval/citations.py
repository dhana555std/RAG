"""
Citations: turn a retrieved chunk's metadata into something a user can open.

A citation carries the file name, the page number, the file's path and a
URL served by this API (GET /files/{doc_id}). For PDFs the URL ends in
#page=N, so browsers open the cited page directly. Other file types link
to the file only; the page number is still reported.
"""

import re
from urllib.parse import quote

_CITED_PATTERN = re.compile(r"\[S(\d+)\]")


def build_citation(source_id: str, metadata: dict, base_url: str) -> dict:
    """
    Args:
        source_id: Identifier used in the answer, e.g. "S1".
        metadata: Metadata of the retrieved chunk.
        base_url: Public address of this API, e.g. "http://127.0.0.1:8000".
    """

    doc_id = metadata.get("doc_id")
    page_number = metadata.get("page_number")

    url = None
    if doc_id:
        url = f"{base_url.rstrip('/')}/files/{quote(doc_id, safe='/')}"
        if metadata.get("file_type") == "pdf" and page_number:
            url += f"#page={page_number}"

    return {
        "source_id": source_id,
        "doc_id": doc_id,
        "file_name": metadata.get("file_name"),
        "page_number": page_number,
        "path": metadata.get("source"),
        "url": url,
        "reranker_score": round(float(metadata.get("reranker_score", 0.0)), 4),
    }


def cited_source_ids(answer: str) -> set[str]:
    """Source identifiers the answer actually refers to, e.g. {"S1", "S3"}."""

    return {f"S{number}" for number in _CITED_PATTERN.findall(answer)}
