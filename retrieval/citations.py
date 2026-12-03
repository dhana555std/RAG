"""
Citations: turn a retrieved chunk's metadata into a reference to its source.

A citation names the file, gives its path on this machine, and reports
the page number as plain output. No links are generated: the documents
are local files, so the path is the reference.
"""

import re

_BRACKETS = re.compile(r"\[([^\]]*)\]")
_SOURCE_ID = re.compile(r"\bS(\d+)\b")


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


def describe_source(citation: dict) -> str:
    """
    Short human-readable reference, e.g. "leave.pdf, page 4".

    The page is left out when unknown (for example a .txt file).
    """

    name = citation.get("file_name") or citation.get("doc_id") or "Unknown file"
    page = citation.get("page_number")

    return f"{name}, page {page}" if page else name


def cited_source_ids(answer: str) -> set[str]:
    """
    Source identifiers the answer refers to, e.g. {"S1", "S3"}.

    Handles single labels ("[S1]"), separate brackets ("[S1][S3]") and
    combined ones ("[S1, S3]", "[S1; S3]").
    """

    cited = set()

    for group in _BRACKETS.findall(answer):
        cited.update(f"S{number}" for number in _SOURCE_ID.findall(group))

    return cited
