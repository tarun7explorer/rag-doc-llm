"""
core/parser.py
==============
Production-ready document parser for PDF, DOCX, and TXT files.

Supports:
- PDF:  PyMuPDF (fitz) for text-layer extraction + pdfplumber for table
        detection. Falls back to page-level dict extraction for complex
        layouts common in logistics documents (shipping manifests,
        waybills, customs forms).
- DOCX: python-docx for paragraphs and embedded tables.
- TXT:  Plain UTF-8 / Latin-1 read with BOM handling.

All parsers return a list of ``PageContent`` dataclass instances so the
rest of the pipeline (chunker, embedder) can work uniformly regardless of
the source format.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public data contract
# ---------------------------------------------------------------------------

@dataclass
class PageContent:
    """
    Represents the extracted content of a single logical "page" or section.

    Attributes
    ----------
    page_number : int
        1-based page / section index within the source document.
    text : str
        Raw extracted text (may include table rows joined with whitespace).
    tables : list[list[list[str]]]
        List of tables found on this page.  Each table is a list of rows;
        each row is a list of cell strings.  Empty when no tables detected.
    source_path : str
        Absolute path of the originating file (useful for citation metadata).
    """

    page_number: int
    text: str
    tables: List[List[List[str]]] = field(default_factory=list)
    source_path: str = ""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _clean_text(raw: str) -> str:
    """
    Normalize whitespace artefacts produced by PDF extraction libraries.

    - Collapses runs of more than two consecutive blank lines into two.
    - Strips trailing whitespace from each line.
    - Removes null bytes / control characters that corrupt downstream
      embedding calls.
    """
    if not raw:
        return ""
    # Remove null bytes and other non-printable control chars (keep newlines/tabs)
    raw = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw)
    # Strip trailing spaces per line
    lines = [line.rstrip() for line in raw.splitlines()]
    # Collapse runs of >1 consecutive blank lines into exactly one blank line
    cleaned: List[str] = []
    prev_blank = False
    for line in lines:
        if line == "":
            if not prev_blank:
                cleaned.append(line)
            prev_blank = True
        else:
            prev_blank = False
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def _table_to_text(table: List[List[Optional[str]]]) -> str:
    """
    Serialise a 2-D table (list of rows / list of cells) into a compact
    markdown-style string so that it can be embedded as part of the page
    text without losing structural context.

    Example output::

        | Origin | Destination | Weight |
        | Shanghai | Rotterdam | 24 000 kg |
    """
    rows_text: List[str] = []
    for row in table:
        cells = [str(cell).strip() if cell is not None else "" for cell in row]
        rows_text.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows_text)


# ---------------------------------------------------------------------------
# PDF parser
# ---------------------------------------------------------------------------

def parse_pdf(file_path: str | Path) -> List[PageContent]:
    """
    Extract text and tables from a PDF file.

    Strategy
    --------
    1. Open with **PyMuPDF** (``fitz``) and attempt ``get_text("text")``
       on each page — this is fast and handles most digital PDFs.
    2. Simultaneously open with **pdfplumber** to extract tables page by
       page.  Tables are serialised to markdown-style text *and* stored
       separately in ``PageContent.tables`` for structured downstream use.
    3. If a page yields no text from step 1 (scanned / image-only page),
       attempt ``get_text("dict")`` block reconstruction as a fallback.
    4. The final page text is the merged output of prose text + table text.

    Parameters
    ----------
    file_path : str or Path
        Path to the PDF file to parse.

    Returns
    -------
    List[PageContent]
        One entry per PDF page.

    Raises
    ------
    FileNotFoundError
        If ``file_path`` does not exist.
    RuntimeError
        If PyMuPDF fails to open the file.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError(
            "PyMuPDF is required for PDF parsing.  "
            "Install it with: pip install pymupdf"
        ) from exc

    # Optional pdfplumber for table extraction; degrade gracefully if absent
    try:
        import pdfplumber
        _has_pdfplumber = True
    except ImportError:
        logger.warning(
            "pdfplumber not installed — table extraction from PDFs is disabled. "
            "Install with: pip install pdfplumber"
        )
        _has_pdfplumber = False

    pages: List[PageContent] = []

    logger.info("Parsing PDF: %s", file_path)

    try:
        fitz_doc = fitz.open(str(file_path))
    except Exception as exc:
        raise RuntimeError(f"PyMuPDF could not open '{file_path}': {exc}") from exc

    # Build a dict of page-index → list of pdfplumber tables (if available)
    plumber_tables: dict[int, List[List[List[str]]]] = {}
    if _has_pdfplumber:
        try:
            with pdfplumber.open(str(file_path)) as plumber_doc:
                for page_idx, pb_page in enumerate(plumber_doc.pages):
                    raw_tables = pb_page.extract_tables() or []
                    if raw_tables:
                        # Normalise: ensure every cell is a string
                        normalised = [
                            [
                                [str(cell) if cell is not None else "" for cell in row]
                                for row in tbl
                            ]
                            for tbl in raw_tables
                        ]
                        plumber_tables[page_idx] = normalised
        except Exception as exc:
            logger.warning(
                "pdfplumber table extraction failed for '%s': %s — continuing without tables.",
                file_path, exc,
            )

    for page_idx in range(len(fitz_doc)):
        fitz_page = fitz_doc[page_idx]
        page_number = page_idx + 1

        # --- Primary text extraction ---
        prose_text = fitz_page.get_text("text")  # type: ignore[arg-type]

        # --- Fallback: block-level reconstruction for sparse / image pages ---
        if not prose_text.strip():
            try:
                blocks = fitz_page.get_text("dict")["blocks"]  # type: ignore[index]
                lines_from_blocks: List[str] = []
                for block in blocks:
                    if block.get("type") == 0:  # text block
                        for line in block.get("lines", []):
                            span_texts = [
                                span.get("text", "") for span in line.get("spans", [])
                            ]
                            lines_from_blocks.append("".join(span_texts))
                prose_text = "\n".join(lines_from_blocks)
            except Exception as exc:
                logger.debug(
                    "Block-level fallback failed for page %d of '%s': %s",
                    page_number, file_path, exc,
                )

        # --- Merge table text into prose ---
        tables_on_page = plumber_tables.get(page_idx, [])
        table_text_parts: List[str] = [_table_to_text(t) for t in tables_on_page]
        full_text_parts = [prose_text] + table_text_parts
        combined_text = _clean_text("\n\n".join(filter(None, full_text_parts)))

        pages.append(
            PageContent(
                page_number=page_number,
                text=combined_text,
                tables=tables_on_page,
                source_path=str(file_path.resolve()),
            )
        )
        logger.debug(
            "Page %d/%d — %d chars, %d table(s)",
            page_number, len(fitz_doc), len(combined_text), len(tables_on_page),
        )

    fitz_doc.close()
    logger.info("PDF parsing complete: %d pages extracted from '%s'", len(pages), file_path)
    return pages


# ---------------------------------------------------------------------------
# DOCX parser
# ---------------------------------------------------------------------------

def parse_docx(file_path: str | Path) -> List[PageContent]:
    """
    Extract text and tables from a Microsoft Word (.docx) file.

    Because DOCX files have no hard page boundaries in the XML, the entire
    document is returned as a **single** ``PageContent`` instance (page 1).
    Tables are extracted separately and their markdown representation is
    appended to the text body.

    Paragraph style names are used to inject lightweight structure markers::

        # Heading 1 text
        ## Heading 2 text

    This aids the chunker in making semantically coherent splits at
    section boundaries.

    Parameters
    ----------
    file_path : str or Path
        Path to the .docx file.

    Returns
    -------
    List[PageContent]
        A single-element list containing the full document content.

    Raises
    ------
    FileNotFoundError
        If ``file_path`` does not exist.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"DOCX not found: {file_path}")

    try:
        from docx import Document
        from docx.oxml.ns import qn
    except ImportError as exc:
        raise ImportError(
            "python-docx is required for DOCX parsing.  "
            "Install with: pip install python-docx"
        ) from exc

    logger.info("Parsing DOCX: %s", file_path)

    doc = Document(str(file_path))
    text_parts: List[str] = []
    all_tables: List[List[List[str]]] = []

    # Heading style → markdown prefix mapping
    HEADING_PREFIX: dict[str, str] = {
        "heading 1": "#",
        "heading 2": "##",
        "heading 3": "###",
        "heading 4": "####",
        "title": "#",
        "subtitle": "##",
    }

    # python-docx iterates body elements in document order, but paragraphs
    # and tables are separate iterables — we reconstruct order via the XML body.
    body = doc.element.body
    for child in body:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

        if tag == "p":
            # Paragraph
            from docx.text.paragraph import Paragraph
            para = Paragraph(child, doc)
            raw_text = para.text.strip()
            if not raw_text:
                continue
            style_name = (para.style.name or "").lower()
            prefix = HEADING_PREFIX.get(style_name, "")
            if prefix:
                text_parts.append(f"\n{prefix} {raw_text}\n")
            else:
                text_parts.append(raw_text)

        elif tag == "tbl":
            # Table
            from docx.table import Table
            tbl = Table(child, doc)
            table_data: List[List[str]] = []
            for row in tbl.rows:
                row_data = [cell.text.strip() for cell in row.cells]
                table_data.append(row_data)
            all_tables.append(table_data)
            # Embed markdown-style table into the text stream for context
            text_parts.append("\n" + _table_to_text(table_data) + "\n")

    combined_text = _clean_text("\n".join(text_parts))
    logger.info(
        "DOCX parsing complete: %d chars, %d table(s) from '%s'",
        len(combined_text), len(all_tables), file_path,
    )

    return [
        PageContent(
            page_number=1,
            text=combined_text,
            tables=all_tables,
            source_path=str(file_path.resolve()),
        )
    ]


# ---------------------------------------------------------------------------
# TXT parser
# ---------------------------------------------------------------------------

def parse_txt(file_path: str | Path) -> List[PageContent]:
    """
    Read a plain-text file and return its content as a single ``PageContent``.

    Encoding is detected in order: UTF-8-BOM → UTF-8 → Latin-1 (fallback).
    The Latin-1 fallback is lossless for byte sequences that are not valid
    UTF-8, which is common in older logistics EDI exports.

    Parameters
    ----------
    file_path : str or Path
        Path to the .txt file.

    Returns
    -------
    List[PageContent]
        A single-element list.

    Raises
    ------
    FileNotFoundError
        If ``file_path`` does not exist.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"TXT file not found: {file_path}")

    logger.info("Parsing TXT: %s", file_path)

    raw_bytes = file_path.read_bytes()

    # Try encodings in order of preference
    text: Optional[str] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            logger.debug("Decoded '%s' as %s", file_path.name, encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue

    if text is None:
        # Last-resort: replace undecodable bytes with the Unicode replacement char
        text = raw_bytes.decode("utf-8", errors="replace")
        logger.warning(
            "Could not cleanly decode '%s'; replacement characters may appear.", file_path
        )

    cleaned = _clean_text(text)
    logger.info("TXT parsing complete: %d chars from '%s'", len(cleaned), file_path)

    return [
        PageContent(
            page_number=1,
            text=cleaned,
            tables=[],
            source_path=str(file_path.resolve()),
        )
    ]


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def parse_document(file_path: str | Path) -> List[PageContent]:
    """
    Auto-detect file format and dispatch to the appropriate parser.

    Supported extensions: ``.pdf``, ``.docx``, ``.txt``

    Parameters
    ----------
    file_path : str or Path
        Path to the document.

    Returns
    -------
    List[PageContent]
        Parsed page content, one element per logical page / section.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file extension is not supported.
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    DISPATCH = {
        ".pdf": parse_pdf,
        ".docx": parse_docx,
        ".doc": parse_docx,   # python-docx can sometimes handle legacy .doc
        ".txt": parse_txt,
        ".text": parse_txt,
        ".log": parse_txt,    # logistics log files treated as plain text
        ".csv": parse_txt,    # CSVs ingested as raw text; chunker handles rows
    }

    parser_fn = DISPATCH.get(suffix)
    if parser_fn is None:
        raise ValueError(
            f"Unsupported file format '{suffix}' for '{file_path.name}'. "
            f"Supported formats: {', '.join(sorted(DISPATCH))}"
        )

    logger.info("Dispatching '%s' to %s", file_path.name, parser_fn.__name__)
    return parser_fn(file_path)