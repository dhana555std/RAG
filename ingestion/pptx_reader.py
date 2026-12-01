"""
Read a .pptx file slide by slide, using only the Python standard library
(so it behaves the same on Windows, macOS and Linux).

Slides are real pages of a presentation, so the slide number is used as
the page number. Slides are read in presentation order (not file-name
order), and each slide's speaker notes are included.

Not read: text inside images, charts and SmartArt diagrams.
"""

import posixpath
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"

# Placeholders on a slide that hold boilerplate, not content.
_SLIDE_NOISE = {"sldNum", "ftr", "dt"}


def _resolve(base_dir: str, target: str) -> str:
    """Resolve a relationship target to a path inside the zip."""

    if target.startswith("/"):
        return target.lstrip("/")

    return posixpath.normpath(posixpath.join(base_dir, target))


def _relationships(archive: zipfile.ZipFile, rels_path: str) -> list[ET.Element]:
    try:
        return list(ET.fromstring(archive.read(rels_path)))
    except KeyError:
        return []


def _placeholder_type(shape: ET.Element) -> Optional[str]:
    placeholder = shape.find(f"{_P}nvSpPr/{_P}nvPr/{_P}ph")

    if placeholder is None:
        return None

    return placeholder.get("type", "obj")


def _paragraph_text(paragraph: ET.Element) -> str:
    parts = []

    for element in paragraph.iter():
        if element.tag == _A + "t":
            parts.append(element.text or "")
        elif element.tag == _A + "br":
            parts.append("\n")
        elif element.tag == _A + "tab":
            parts.append("\t")

    return "".join(parts)


def _collect(element: ET.Element, lines: list[str], notes: bool) -> None:
    tag = element.tag

    if tag == _MC + "Fallback":
        return

    if tag == _P + "sp":
        kind = _placeholder_type(element)

        # Notes pages: keep only the notes text box. Slides: drop
        # slide numbers, footers and dates.
        if notes and kind != "body":
            return
        if not notes and kind in _SLIDE_NOISE:
            return

    if tag == _A + "p":
        text = _paragraph_text(element).strip()
        if text:
            lines.append(text)
        return

    for child in element:
        _collect(child, lines, notes)


def _text(archive: zipfile.ZipFile, part: str, notes: bool) -> str:
    lines: list[str] = []
    _collect(ET.fromstring(archive.read(part)), lines, notes)
    return "\n".join(lines)


def read_pptx_slides(path: Path) -> list[tuple[int, str]]:
    """
    (slide_number, text) for every slide that has text, in presentation
    order. Speaker notes are appended to their slide.

    Raises:
        zipfile.BadZipFile / KeyError / ET.ParseError: not a valid .pptx.
    """

    slides = []

    with zipfile.ZipFile(path) as archive:

        presentation = ET.fromstring(archive.read("ppt/presentation.xml"))
        targets = {
            rel.get("Id"): _resolve("ppt", rel.get("Target", ""))
            for rel in _relationships(archive, "ppt/_rels/presentation.xml.rels")
        }

        slide_ids = [
            element.get(_R + "id")
            for element in presentation.iter(_P + "sldId")
        ]

        for number, rel_id in enumerate(slide_ids, start=1):

            part = targets.get(rel_id)

            if not part:
                continue

            text = _text(archive, part, notes=False)

            # Speaker notes live in a separate part linked from the slide.
            directory, name = posixpath.split(part)
            for rel in _relationships(archive, f"{directory}/_rels/{name}.rels"):
                if rel.get("Type", "").endswith("/notesSlide"):
                    notes_text = _text(
                        archive, _resolve(directory, rel.get("Target", "")), notes=True
                    )
                    if notes_text:
                        text = f"{text}\n\nSpeaker notes:\n{notes_text}".strip()

            if text.strip():
                slides.append((number, text))

    return slides
