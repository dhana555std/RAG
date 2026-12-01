"""
Citations: turn a retrieved chunk's metadata into a reference to its source.

A citation names the file, gives its path on this machine, and reports
the page number as plain output. No links are generated: the documents
are local files, so the path is the reference.
"""

import re

_CITED_PATTERN = re.compile(r"\[S(\d+)\]")


def build_citation(source_id: str, metadata: dict) -> dict:
    """
    Args:
        source_id: Identifier used in the answer, e.g. "S1".
        metadata: Metadata of the retrieved chunk.

    page_number is None when the page is unknown (a .txt file, or a Word
    document whose pages cannot be determined). For .pptx it is the
    slide number. page_source says where it came
    from: "pdf", "word_markers", "libreoffice", "slide" or "none".
    """

    return {
        "source_id": source_id,
        "doc_id": metadata.get("doc_id"),
        "file_name": metadata.get("file_name"),
        "path": metadata.get("source"),
        "page_number": metadata.get("page_number"),
        "page_source": metadata.get("page_source"),
        "reranker_score": round(float(metadata.get("reranker_score", 0.0)), 4),
    }


def cited_source_ids(answer: str) -> set[str]:
    """Source identifiers the answer actually refers to, e.g. {"S1", "S3"}."""

    return {f"S{number}" for number in _CITED_PATTERN.findall(answer)}
