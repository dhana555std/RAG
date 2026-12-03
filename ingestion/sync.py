"""
Source sync: make the vector database match SOURCE_DIR.

  file on disk, not in DB            -> add
  file in both, content changed      -> update (chunks + metadata replaced)
  file in DB, no longer on disk      -> delete (chunks + metadata removed)
  file in both, content identical    -> left alone

A renamed or moved file shows up as one delete (old name) and one add
(new name). One failing file is reported and does not stop the others.
"""

from ingestion.document_loader import (
    SUPPORTED_EXTENSIONS,
    file_content_hash,
    list_source_files,
    to_doc_id,
)
from ingestion.document_ops import add_document, delete_document, update_document
from ingestion.vector_store import get_ingested_hashes


def sync_source(force: bool = False) -> dict:
    """
    Bring the database in line with SOURCE_DIR.

    Args:
        force: Re-ingest every file already in the database, even if
               its content hash is unchanged (e.g. after changing the
               chunking settings).
    """

    on_disk = {
        to_doc_id(path): path
        for path in list_source_files()
        if path.suffix.lower() in SUPPORTED_EXTENSIONS
    }
    in_db = get_ingested_hashes()

    report = {
        "added": [],
        "updated": [],
        "deleted": [],
        "unchanged": [],
        "failed": [],
    }

    def run(action, bucket, doc_id):
        try:
            action(doc_id)
            report[bucket].append(doc_id)
        except Exception as error:
            # One bad file must not stop the others.
            report["failed"].append({"doc_id": doc_id, "reason": str(error)})

    for doc_id in sorted(in_db.keys() - on_disk.keys()):
        run(delete_document, "deleted", doc_id)

    for doc_id in sorted(on_disk):
        if doc_id not in in_db:
            run(add_document, "added", doc_id)
        elif force or in_db[doc_id] != file_content_hash(on_disk[doc_id]):
            run(update_document, "updated", doc_id)
        else:
            report["unchanged"].append(doc_id)

    return report
