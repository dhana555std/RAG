
"""
Module: document_loader.py

Purpose:
    Discover and load source documents from the configured SOURCE_DIR.

Supported formats:
    - PDF  (.pdf)
    - Word (.docx)
    - Word legacy format (.doc)      (needs LibreOffice)
    - PowerPoint (.pptx)             (one page per slide)
    - Plain text (.txt)              (no pages)

Responsibilities:
    1. Read SOURCE_DIR from the project .env file.
    2. Recursively discover supported files.
    3. Extract textual content from each file.
    4. Preserve document-level metadata.
    5. Return content as LangChain Document objects.

Metadata captured:
    - source: Absolute path of the source document.
    - file_name: Original filename.
    - file_type: File extension.
    - file_size_bytes: Original file size.
    - content_hash: SHA-256 of the file (change detection).
    - last_modified: Last modification timestamp.
    - page_number: Page number (PDF always; DOCX when it can be
      determined, see DOCX_PAGE_MODE).
    - page_source: Where page_number came from: "pdf",
      "word_markers", "libreoffice", "slide" or "none".

Important:
    PDF files are loaded page by page to preserve page-level
    traceability for future retrieval and citation.

    DOCX files are split into pages when the page boundaries can be
    determined (see load_docx); otherwise they load as one document.

    Legacy DOC files are converted to PDF using LibreOffice in
    headless mode and read page by page.

    PPTX files give one Document per slide (slide number = page number).

    TXT files have no pages and load as one Document.

    LibreOffice must be installed separately on the operating
    system. It is not a Python package.
"""

import codecs
import hashlib
import os
import shutil
import subprocess
import tempfile

from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_core.documents import Document

from ingestion.docx_reader import read_docx_pages
from ingestion.pptx_reader import read_pptx_slides


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

# Resolve project root independently of the execution directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load environment variables from the project root.
load_dotenv(PROJECT_ROOT / ".env", override=True)

# Read the source directory from .env.
SOURCE_DIR = Path(
    os.getenv("SOURCE_DIR", "data/source")
)

# Convert relative paths into absolute paths.
if not SOURCE_DIR.is_absolute():
    SOURCE_DIR = PROJECT_ROOT / SOURCE_DIR

# Only these file formats will be processed.
SUPPORTED_EXTENSIONS = {
    ".doc",
    ".docx",
    ".pdf",
    ".pptx",
    ".txt"
}

# LibreOffice executable configuration.
# The environment variable takes precedence.
LIBREOFFICE_PATH = os.getenv("LIBREOFFICE_PATH")

# How DOCX page numbers are determined (see load_docx):
#   auto        Word's saved page markers, then LibreOffice, else no page numbers
#   markers     Word's saved page markers only
#   libreoffice convert to PDF with LibreOffice only
#   none        never assign DOCX page numbers
DOCX_PAGE_MODE = os.getenv("DOCX_PAGE_MODE", "auto").strip().lower()
VALID_DOCX_PAGE_MODES = {"auto", "markers", "libreoffice", "none"}

def to_doc_id(file_path: Path) -> str:
    """The file's 'shelf label': its path inside SOURCE_DIR, e.g. 'hr/leave.pdf'."""
    return file_path.resolve().relative_to(SOURCE_DIR.resolve()).as_posix()


# ---------------------------------------------------------
# COMMON METADATA EXTRACTION
# ---------------------------------------------------------

def file_content_hash(file_path: Path) -> str:
    """SHA-256 of the file's bytes. Used to detect edited files."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_file_metadata(file_path: Path) -> dict:
    """
    Extract common metadata associated with a source file.

    Args:
        file_path (Path):
            Absolute path of the source document.

    Returns:
        dict:
            Metadata that will be attached to LangChain
            Document objects and eventually stored in ChromaDB.
    """

    stat = file_path.stat()

    return {
        "source": str(file_path.resolve()),
        "doc_id": to_doc_id(file_path),
        "file_name": file_path.name,
        "file_type": file_path.suffix.lower().replace(".", ""),
        "file_size_bytes": stat.st_size,
        "content_hash": file_content_hash(file_path),
        "last_modified": datetime.fromtimestamp(
            stat.st_mtime,
            tz=timezone.utc
        ).isoformat()
    }


# ---------------------------------------------------------
# PDF LOADER
# ---------------------------------------------------------

def _read_pdf_pages(file_path: Path) -> list[tuple[int, str]]:
    """(page_number, text) for every non-empty page of a PDF."""

    reader = PdfReader(str(file_path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        # Ignore empty pages.
        if text.strip():
            pages.append((page_number, text))

    return pages


def _page_documents(
    pages: list[tuple[int, str]],
    metadata: dict,
    page_source: str
) -> list[Document]:
    """One Document per page, carrying page_number and page_source."""

    return [
        Document(
            page_content=text,
            metadata={
                **metadata,
                "page_number": page_number,
                "page_source": page_source
            }
        )
        for page_number, text in pages
        if text.strip()
    ]


def load_pdf(file_path: Path) -> list[Document]:
    """
    Extract text from a PDF file page by page.

    Each PDF page becomes a separate LangChain Document, which
    preserves the page number for citations.

    Args:
        file_path (Path):
            PDF file path.

    Returns:
        list[Document]:
            One LangChain Document per non-empty PDF page.
    """

    return _page_documents(
        _read_pdf_pages(file_path),
        get_file_metadata(file_path),
        "pdf"
    )


# ---------------------------------------------------------
# DOCX LOADER
# ---------------------------------------------------------

def _pages_via_libreoffice(file_path: Path) -> list[tuple[int, str]]:
    """
    Convert a .docx / .doc to PDF with LibreOffice and return its pages.

    Uses a throw-away LibreOffice profile so it works even while
    LibreOffice is open, and pathlib/subprocess only (no shell), so it
    behaves the same on Windows, macOS and Linux.
    """

    soffice_path = get_libreoffice_executable()

    with tempfile.TemporaryDirectory() as temp_dir:

        subprocess.run(
            [
                soffice_path,
                f"-env:UserInstallation={(Path(temp_dir) / 'profile').as_uri()}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                temp_dir,
                str(file_path.resolve())
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=180
        )

        pdf_path = Path(temp_dir) / f"{file_path.stem}.pdf"

        if not pdf_path.exists():
            raise RuntimeError("LibreOffice produced no PDF.")

        return _read_pdf_pages(pdf_path)


def load_docx(file_path: Path) -> list[Document]:
    """
    Extract text from a Microsoft Word DOCX document, page by page
    when possible.

    A DOCX file does not store its pages, so page numbers come from
    (in the order tried, controlled by DOCX_PAGE_MODE):

        1. Word's own page markers saved in the file
           (ingestion/docx_reader.py). Pure Python, any OS.
        2. A LibreOffice conversion to PDF, if LibreOffice is found.
        3. Nothing: the document loads as one Document without a
           page_number. A missing page number is preferred to a wrong one.

    page_source in the metadata records which method was used.

    Args:
        file_path (Path):
            DOCX file path.

    Returns:
        list[Document]:
            One Document per page, or a single Document when pages
            are unknown. Empty if the file has no text.
    """

    mode = DOCX_PAGE_MODE

    if mode not in VALID_DOCX_PAGE_MODES:
        raise ValueError(
            f"DOCX_PAGE_MODE='{mode}' is not valid. "
            f"Use one of: {', '.join(sorted(VALID_DOCX_PAGE_MODES))}."
        )

    parsed = read_docx_pages(file_path)

    if not parsed.text.strip():
        return []

    metadata = get_file_metadata(file_path)

    if mode in ("auto", "markers"):

        if parsed.trustworthy:
            return _page_documents(
                list(enumerate(parsed.pages, start=1)),
                metadata,
                "word_markers"
            )

        if mode == "markers":
            print(
                f"Warning: no reliable page markers in {file_path.name}; "
                f"page numbers unavailable."
            )

    if mode in ("auto", "libreoffice"):

        try:
            pages = _pages_via_libreoffice(file_path)

            if pages:
                return _page_documents(pages, metadata, "libreoffice")

        except Exception as exc:
            print(
                f"Warning: could not determine pages for "
                f"{file_path.name} with LibreOffice: {exc}"
            )

    return [
        Document(
            page_content=parsed.text,
            metadata={**metadata, "page_source": "none"}
        )
    ]


# ---------------------------------------------------------
# LEGACY DOC LOADER
# ---------------------------------------------------------

def get_libreoffice_executable() -> str:
    """
    Locate the LibreOffice executable.

    Lookup order:
        1. LIBREOFFICE_PATH environment variable.
        2. Executable available in system PATH.
        3. Default installation paths (macOS, Linux, Windows).

    Returns:
        str:
            Absolute path to the LibreOffice executable.

    Raises:
        FileNotFoundError:
            If LibreOffice cannot be located.
    """

    # First priority: explicitly configured executable.
    if LIBREOFFICE_PATH:
        executable = Path(LIBREOFFICE_PATH).expanduser()

        if executable.is_file():
            return str(executable)

        raise FileNotFoundError(
            f"Configured LibreOffice executable not found: "
            f"{executable}"
        )

    # Second priority: search system PATH.
    executable = shutil.which("soffice")

    if executable:
        return executable

    # Third priority: default installation locations per OS.
    default_locations = [
        Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"),
        Path("/usr/bin/soffice"),
        Path("/usr/local/bin/soffice"),
    ]

    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        base = os.environ.get(variable)
        if base:
            default_locations.append(
                Path(base) / "LibreOffice" / "program" / "soffice.exe"
            )

    for location in default_locations:
        if location.is_file():
            return str(location)

    raise FileNotFoundError(
        "LibreOffice executable not found. "
        "Install LibreOffice or configure LIBREOFFICE_PATH "
        "in the project .env file."
    )


def _load_doc_text_only(file_path: Path) -> list[Document]:
    """
    Extract text from legacy Microsoft Word DOC files (no page numbers).

    Uses LibreOffice in headless mode to convert DOC files
    into TXT files, then reads the extracted text.

    LibreOffice must be installed separately on the operating
    system. No additional Python package is required.

    Args:
        file_path (Path):
            Legacy DOC file path.

    Returns:
        list[Document]:
            A list containing one Document if text exists.
    """

    try:

        # Locate LibreOffice executable.
        soffice_path = get_libreoffice_executable()

        # Create a temporary directory for converted TXT files.
        with tempfile.TemporaryDirectory() as temp_dir:

            # Convert DOC to TXT using LibreOffice.
            result = subprocess.run(
                [
                    soffice_path,
                    "--headless",
                    "--convert-to",
                    "txt:Text",
                    "--outdir",
                    temp_dir,
                    str(file_path.resolve())
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=120
            )

            # LibreOffice generates a TXT file with the
            # same filename as the original DOC file.
            output_file = (
                Path(temp_dir) / f"{file_path.stem}.txt"
            )

            # Validate conversion output.
            if not output_file.exists():

                raise RuntimeError(
                    f"LibreOffice conversion failed for "
                    f"{file_path}. "
                    f"Output: {result.stdout} {result.stderr}"
                )

            # Read the extracted text.
            text = output_file.read_text(
                encoding="utf-8-sig",
                errors="replace"
            )

    except FileNotFoundError as exc:

        raise RuntimeError(
            f"LibreOffice executable not found while "
            f"processing DOC file: {file_path}"
        ) from exc

    except subprocess.TimeoutExpired as exc:

        raise RuntimeError(
            f"LibreOffice conversion timed out for: {file_path}"
        ) from exc

    except subprocess.CalledProcessError as exc:

        raise RuntimeError(
            f"Unable to convert DOC file: {file_path}. "
            f"Error: {exc.stderr}"
        ) from exc

    if not text.strip():
        return []

    return [
        Document(
            page_content=text,
            metadata={**get_file_metadata(file_path), "page_source": "none"}
        )
    ]


def load_doc(file_path: Path) -> list[Document]:
    """
    Load a legacy Microsoft Word DOC file, page by page.

    The file is converted to PDF with LibreOffice and read page by
    page, so citations carry page numbers (page_source="libreoffice").
    LibreOffice is required: it is the only way to read this format.

    With DOCX_PAGE_MODE=none the text is extracted without pages.

    Raises:
        RuntimeError: LibreOffice is missing or the conversion failed.
    """

    if DOCX_PAGE_MODE == "none":
        return _load_doc_text_only(file_path)

    try:
        pages = _pages_via_libreoffice(file_path)

    except FileNotFoundError as exc:
        raise RuntimeError(
            f"LibreOffice is required to read .doc files but was not "
            f"found ({exc}). Install it or set LIBREOFFICE_PATH in .env."
        ) from exc

    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"LibreOffice conversion timed out for: {file_path}"
        ) from exc

    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Unable to convert DOC file: {file_path}. "
            f"Error: {exc.stderr}"
        ) from exc

    return _page_documents(
        pages,
        get_file_metadata(file_path),
        "libreoffice"
    )


# ---------------------------------------------------------
# PPTX LOADER
# ---------------------------------------------------------

def load_pptx(file_path: Path) -> list[Document]:
    """
    Extract text from a PowerPoint PPTX file, one Document per slide.

    The slide number is the page number, so citations point at the
    slide. Speaker notes are included with their slide.
    """

    return _page_documents(
        read_pptx_slides(file_path),
        get_file_metadata(file_path),
        "slide"
    )


# ---------------------------------------------------------
# TXT LOADER
# ---------------------------------------------------------

def _read_text_file(file_path: Path) -> str:
    """
    Decode a text file the same way on every OS.

    UTF-16 (with byte-order mark) and UTF-8 (with or without a BOM)
    are recognised; anything else is read as Windows-1252.
    """

    raw = file_path.read_bytes()

    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16")

    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def load_txt(file_path: Path) -> list[Document]:
    """
    Load a plain text file as one Document.

    Text files have no pages, so there is no page_number
    (page_source is "none").
    """

    text = _read_text_file(file_path)

    if not text.strip():
        return []

    return [
        Document(
            page_content=text,
            metadata={**get_file_metadata(file_path), "page_source": "none"}
        )
    ]


# ---------------------------------------------------------
# DOCUMENT DISCOVERY AND LOADING
# ---------------------------------------------------------

def load_documents() -> list[Document]:
    """
    Discover and load all supported source documents.

    Processing workflow:
        1. Validate SOURCE_DIR.
        2. Recursively discover files.
        3. Filter by supported extensions.
        4. Select the appropriate document loader.
        5. Collect extracted LangChain Documents.

    Returns:
        list[Document]:
            Collection of loaded documents/pages with metadata.

    Raises:
        FileNotFoundError:
            If SOURCE_DIR does not exist.

        RuntimeError:
            If a supported document cannot be loaded.
    """

    if not SOURCE_DIR.exists():

        raise FileNotFoundError(
            f"Source directory does not exist: {SOURCE_DIR}"
        )

    # Discover supported files recursively.
    files = sorted(
        file_path
        for file_path in SOURCE_DIR.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    documents = []

    print(f"Source directory: {SOURCE_DIR}")
    print(f"Supported files found: {len(files)}")

    for file_path in files:

        print(f"Loading: {file_path.name}")

        try:

            loaded = load_file(file_path)

            documents.extend(loaded)

            print(
                f"  Extracted documents/pages: {len(loaded)}"
            )

        except Exception as exc:

            # Fail explicitly rather than silently skipping
            # documents that could not be processed.
            raise RuntimeError(
                f"Failed to load {file_path}: {exc}"
            ) from exc

    print(
        f"\nTotal documents/pages loaded: {len(documents)}"
    )

    return documents


# ---------------------------------------------------------
# SINGLE-FILE HELPERS (Solution 1)
# ---------------------------------------------------------

def list_source_files() -> list[Path]:
    """All files in SOURCE_DIR, skipping hidden files and Word's ~$ lock files."""
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Source directory does not exist: {SOURCE_DIR}")
    return sorted(
        p for p in SOURCE_DIR.rglob("*")
        if p.is_file() and not p.name.startswith(("~$", "."))
    )


def load_file(file_path: Path) -> list[Document]:
    """Load ONE file with the right loader."""
    extension = file_path.suffix.lower()
    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".doc": load_doc,
        ".pptx": load_pptx,
        ".txt": load_txt,
    }
    if extension not in loaders:
        raise ValueError(f"Unsupported file type: {extension}")
    return loaders[extension](file_path)
