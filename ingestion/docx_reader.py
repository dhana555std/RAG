"""
Read a .docx file page by page, using only the Python standard library
(so it behaves the same on Windows, macOS and Linux).

A .docx file does not store its pages. Pagination is worked out whenever
a program renders the document. What the file does contain:

  - <w:lastRenderedPageBreak/>  written by Microsoft Word at every page
                                boundary of its last layout
  - explicit breaks             <w:br w:type="page"/>, "page break
                                before" paragraphs, next-page section
                                breaks
  - docProps/app.xml <Pages>    Word's page count at last save

This module walks the document in order, splits the text at those
boundaries and reports whether the result can be trusted.
"""

import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"

# With no layout markers, a document counted as a single page is only
# believed if its text is short enough to plausibly fit on one page.
SINGLE_PAGE_MAX_CHARS = 6000


@dataclass
class DocxPages:
    pages: list[str]               # text of each page, in order (may be empty strings)
    has_rendered_markers: bool     # file contains Word's own page-boundary markers
    app_pages: Optional[int]       # <Pages> from docProps/app.xml, if present

    @property
    def text(self) -> str:
        return "\n".join(self.pages)

    @property
    def trustworthy(self) -> bool:
        """True when the page split is believable (see module docstring)."""

        if self.has_rendered_markers:
            return True

        # No Word layout markers. Believe the split only if it agrees
        # with the page count Word recorded when it saved the file.
        if self.app_pages is None or self.app_pages != len(self.pages):
            return False

        if len(self.pages) > 1:
            return True

        return len(self.text) <= SINGLE_PAGE_MAX_CHARS


class _Walker:
    """Collects text per page while walking the XML tree in document order."""

    def __init__(self) -> None:
        self.pages: list[list[str]] = [[]]
        self.has_rendered_markers = False
        self._just_broke = False   # a page was just started explicitly
        self._has_text = False

    def _out(self, text: str) -> None:
        self.pages[-1].append(text)

    def _new_page(self) -> None:
        self.pages.append([])

    def _explicit_break(self) -> None:
        self._new_page()
        # Word usually also writes a rendered marker right after an
        # explicit break; remember not to count that page twice.
        self._just_broke = True

    def walk(self, element: ET.Element) -> None:
        tag = element.tag

        if tag == _MC + "Fallback":
            # Text boxes are stored twice (Choice and Fallback); keep one.
            return

        if tag == _W + "p":
            self._paragraph(element)

        elif tag == _W + "lastRenderedPageBreak":
            self.has_rendered_markers = True
            if self._just_broke:
                self._just_broke = False
            elif self._has_text:
                self._new_page()

        elif tag == _W + "br":
            if element.get(_W + "type") == "page":
                self._explicit_break()
            else:
                self._out("\n")

        elif tag == _W + "t":
            text = element.text or ""
            self._out(text)
            if text.strip():
                self._just_broke = False
                self._has_text = True

        elif tag == _W + "tab":
            self._out("\t")

        else:
            for child in element:
                self.walk(child)

    def _paragraph(self, paragraph: ET.Element) -> None:
        properties = paragraph.find(_W + "pPr")

        if properties is not None:
            before = properties.find(_W + "pageBreakBefore")
            if before is not None and before.get(_W + "val") not in ("0", "false", "off"):
                self._explicit_break()

        for child in paragraph:
            self.walk(child)

        self._out("\n")

        if properties is not None:
            section = properties.find(_W + "sectPr")
            if section is not None:
                kind = section.find(_W + "type")
                value = kind.get(_W + "val") if kind is not None else "nextPage"
                if value != "continuous":
                    self._explicit_break()


def _read_app_pages(archive: zipfile.ZipFile) -> Optional[int]:
    try:
        root = ET.fromstring(archive.read("docProps/app.xml"))
    except (KeyError, ET.ParseError):
        return None

    for element in root.iter():
        if element.tag.endswith("}Pages") and (element.text or "").strip().isdigit():
            return int(element.text.strip())

    return None


def read_docx_pages(path: Path) -> DocxPages:
    """
    Split a .docx into pages.

    Raises:
        zipfile.BadZipFile / KeyError / ET.ParseError: not a valid .docx.
    """

    with zipfile.ZipFile(path) as archive:
        body = ET.fromstring(archive.read("word/document.xml")).find(_W + "body")
        app_pages = _read_app_pages(archive)

    walker = _Walker()
    if body is not None:
        walker.walk(body)

    pages = ["".join(parts) for parts in walker.pages]
    pages = [re.sub(r"\n{3,}", "\n\n", page).strip("\n") for page in pages]

    return DocxPages(
        pages=pages,
        has_rendered_markers=walker.has_rendered_markers,
        app_pages=app_pages,
    )
