"""
core/chunker.py
===============
Smart, logistics-aware text chunking for the RAG pipeline.

Design goals
------------
1. **Semantic coherence** – chunks must not split a table row, a sentence
   about a single shipment, or a regulation clause across two chunks.
2. **Table awareness** – markdown-formatted tables (produced by ``parser.py``)
   are recognised and kept intact whenever possible.
3. **Dense-text tolerance** – logistics documents pack a lot of numeric data
   per line (HS codes, weights, container IDs).  Chunk sizes and overlaps are
   tuned to capture enough context for the embedding model without exceeding
   the token budget of the retriever.
4. **Metadata preservation** – every ``Chunk`` carries the source path and
   page number so that the LLM can cite its answer.

Implementation
--------------
The primary splitter is LangChain's ``RecursiveCharacterTextSplitter``.
A custom pre-processing step identifies table blocks (lines starting with
``|``) and protects them from mid-split by temporarily replacing newlines
inside the table with a sentinel character.  Post-processing restores them.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Sequence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tuneable constants
# ---------------------------------------------------------------------------

#: Target chunk size in characters.
#: all-MiniLM-L6-v2 has a 256 *token* limit (≈ 1 024 chars at avg 4 chars/token).
#: We use 800 to stay comfortably under the model's context window while
#: fitting meaningful logistics content (3–8 table rows or a short paragraph).
DEFAULT_CHUNK_SIZE: int = 800

#: Overlap keeps key context (e.g. a shipment header line) visible across
#: adjacent chunks.  150 chars ≈ 1–2 short sentences / 2–3 table rows.
DEFAULT_CHUNK_OVERLAP: int = 150

#: Separator hierarchy drives the recursive splitting.
#: Order matters: try to split at the largest semantic unit first.
LOGISTICS_SEPARATORS: List[str] = [
    # Section / article breaks (common in shipping T&Cs, INCOTERMS docs)
    "\n\n\n",
    # Paragraph break
    "\n\n",
    # Table sentinel (injected by pre-processing; higher priority than newline)
    "§TABLE_END§",
    # Single newline (used for table rows, bullet points)
    "\n",
    # Sentence boundary (in-line splits when necessary)
    ". ",
    "! ",
    "? ",
    "; ",
    # Last resort: mid-word split avoided by keeping this last
    " ",
    "",
]


# ---------------------------------------------------------------------------
# Public data contract
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """
    A single text chunk ready for embedding and storage in ChromaDB.

    Attributes
    ----------
    text : str
        The chunk's text content.
    chunk_index : int
        0-based index of this chunk within its source document.
    source_path : str
        Absolute path of the originating file.
    page_number : int
        1-based page number (or 1 for formats without page breaks).
    metadata : dict
        Arbitrary extra metadata (e.g. document title, upload timestamp).
        Stored verbatim in the ChromaDB metadata field.
    """

    text: str
    chunk_index: int
    source_path: str = ""
    page_number: int = 1
    metadata: dict = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        """Number of characters in the chunk text."""
        return len(self.text)

    def to_chroma_metadata(self) -> dict:
        """
        Return a flat dict suitable for ChromaDB's ``metadata`` parameter.
        ChromaDB requires all values to be str, int, float, or bool.
        """
        base = {
            "source_path": self.source_path,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "char_count": self.char_count,
        }
        # Merge extra metadata; stringify any non-primitive values
        for k, v in self.metadata.items():
            if isinstance(v, (str, int, float, bool)):
                base[k] = v
            else:
                base[k] = str(v)
        return base


# ---------------------------------------------------------------------------
# Table-protection helpers
# ---------------------------------------------------------------------------

# A table block is a contiguous run of lines that all start with '|'.
_TABLE_BLOCK_RE = re.compile(
    r"((?:^\|[^\n]*\n?)+)",
    re.MULTILINE,
)

_TABLE_INTERNAL_NEWLINE = "§ROW§"   # replaces \n *inside* a table block
_TABLE_END_SENTINEL = "§TABLE_END§" # appended after each table block


def _protect_tables(text: str) -> str:
    """
    Replace newlines *within* markdown table blocks with a placeholder so
    that the recursive splitter never splits a table in the middle of a row.

    A table-end sentinel is appended after each block so the splitter can
    still split *between* tables.

    Parameters
    ----------
    text : str
        Raw page text (may contain ``| col | col |`` style tables).

    Returns
    -------
    str
        Modified text with protected table blocks.
    """
    def _protect_match(m: re.Match) -> str:
        block = m.group(1)
        # Replace all intra-block newlines with the row sentinel
        protected = block.replace("\n", _TABLE_INTERNAL_NEWLINE)
        # Append a block-end sentinel so the splitter can still break here
        return protected + _TABLE_END_SENTINEL + "\n"

    return _TABLE_BLOCK_RE.sub(_protect_match, text)


def _restore_tables(text: str) -> str:
    """
    Undo the table protection applied by :func:`_protect_tables`.

    Parameters
    ----------
    text : str
        Text containing table sentinels.

    Returns
    -------
    str
        Text with original newlines restored inside table blocks.
    """
    text = text.replace(_TABLE_INTERNAL_NEWLINE, "\n")
    text = text.replace(_TABLE_END_SENTINEL, "")
    return text


# ---------------------------------------------------------------------------
# Core chunking logic
# ---------------------------------------------------------------------------

def _build_splitter(
    chunk_size: int,
    chunk_overlap: int,
    separators: List[str],
):
    """
    Instantiate a ``RecursiveCharacterTextSplitter`` with the given settings.

    Parameters
    ----------
    chunk_size : int
        Maximum chunk size in characters.
    chunk_overlap : int
        Overlap between consecutive chunks in characters.
    separators : list[str]
        Ordered list of separator strings for recursive splitting.

    Returns
    -------
    RecursiveCharacterTextSplitter
    """
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        try:
            # Older LangChain ≤ 0.1 kept everything in langchain.text_splitter
            from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "LangChain text splitters are required.  "
                "Install with: pip install langchain-text-splitters"
            ) from exc

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,
        is_separator_regex=False,
        keep_separator=False,
    )


def chunk_page(
    text: str,
    page_number: int = 1,
    source_path: str = "",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: List[str] | None = None,
    base_chunk_index: int = 0,
    extra_metadata: dict | None = None,
) -> List[Chunk]:
    """
    Split a single page/section of text into overlapping ``Chunk`` objects.

    The function applies table-protection pre/post-processing around the
    LangChain splitter so that tables (formatted as markdown ``|`` rows by
    ``parser.py``) are never split mid-row.

    Parameters
    ----------
    text : str
        The page text to split.
    page_number : int
        Source page number (embedded into chunk metadata).
    source_path : str
        Absolute file path of the source document.
    chunk_size : int
        Target maximum chunk size in characters (default: 800).
    chunk_overlap : int
        Character overlap between consecutive chunks (default: 150).
    separators : list[str] or None
        Custom separator list.  Defaults to ``LOGISTICS_SEPARATORS``.
    base_chunk_index : int
        Starting value for ``Chunk.chunk_index``.  Pass the running total
        when calling this function for multiple pages.
    extra_metadata : dict or None
        Additional key-value pairs merged into each chunk's metadata.

    Returns
    -------
    List[Chunk]
        Ordered list of chunks for this page.  May be empty if ``text``
        is blank after stripping.
    """
    if not text or not text.strip():
        logger.debug("Skipping empty page %d from '%s'", page_number, source_path)
        return []

    seps = separators if separators is not None else LOGISTICS_SEPARATORS
    splitter = _build_splitter(chunk_size, chunk_overlap, seps)

    # Protect table blocks before splitting
    protected_text = _protect_tables(text)

    raw_chunks: List[str] = splitter.split_text(protected_text)

    chunks: List[Chunk] = []
    for i, raw in enumerate(raw_chunks):
        restored = _restore_tables(raw).strip()
        if not restored:
            continue  # skip sentinels that ended up alone in a chunk
        chunks.append(
            Chunk(
                text=restored,
                chunk_index=base_chunk_index + i,
                source_path=source_path,
                page_number=page_number,
                metadata=extra_metadata or {},
            )
        )

    logger.debug(
        "Page %d → %d chunk(s) [sizes: %s]",
        page_number,
        len(chunks),
        ", ".join(str(c.char_count) for c in chunks),
    )
    return chunks


def chunk_documents(
    pages: "Sequence[object]",  # Sequence[PageContent] — avoid circular import
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: List[str] | None = None,
    extra_metadata: dict | None = None,
) -> List[Chunk]:
    """
    Chunk an entire parsed document (list of ``PageContent`` objects) into
    a flat list of ``Chunk`` objects suitable for embedding and insertion
    into ChromaDB.

    This is the primary entry point used by the ingestion pipeline.

    Parameters
    ----------
    pages : Sequence[PageContent]
        Output from ``core.parser.parse_document()``.
    chunk_size : int
        Target chunk size in characters.
    chunk_overlap : int
        Overlap between consecutive chunks.
    separators : list[str] or None
        Override the default ``LOGISTICS_SEPARATORS``.
    extra_metadata : dict or None
        Merged into every chunk's metadata (e.g. ``{"doc_title": "BoL #123"}``).

    Returns
    -------
    List[Chunk]
        All chunks across all pages, with globally unique ``chunk_index``
        values (sequential, 0-based).

    Notes
    -----
    Pages with no extractable text (e.g. pure-image pages in a scanned PDF)
    are silently skipped.  A warning is emitted so operators can follow up
    with an OCR step if needed.
    """
    all_chunks: List[Chunk] = []
    running_index: int = 0
    skipped_pages: List[int] = []

    for page in pages:
        # Duck-typed access — works with PageContent dataclass
        text: str = getattr(page, "text", "") or ""
        page_number: int = getattr(page, "page_number", 1)
        source_path: str = getattr(page, "source_path", "")

        if not text.strip():
            skipped_pages.append(page_number)
            continue

        page_chunks = chunk_page(
            text=text,
            page_number=page_number,
            source_path=source_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            base_chunk_index=running_index,
            extra_metadata=extra_metadata,
        )
        all_chunks.extend(page_chunks)
        running_index += len(page_chunks)

    if skipped_pages:
        logger.warning(
            "Skipped %d empty page(s) in '%s': %s. "
            "Consider running OCR if the document is scanned.",
            len(skipped_pages),
            pages[0].source_path if pages else "unknown",  # type: ignore[index]
            skipped_pages,
        )

    logger.info(
        "Chunking complete: %d total chunk(s) from %d page(s) (skipped %d empty).",
        len(all_chunks),
        len(pages),
        len(skipped_pages),
    )
    return all_chunks


# ---------------------------------------------------------------------------
# Convenience function: parse + chunk in one call
# ---------------------------------------------------------------------------

def parse_and_chunk(
    file_path: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    extra_metadata: dict | None = None,
) -> List[Chunk]:
    """
    One-liner helper: parse a document and immediately chunk it.

    Equivalent to::

        pages = parse_document(file_path)
        chunks = chunk_documents(pages, ...)

    Parameters
    ----------
    file_path : str
        Path to the document (PDF, DOCX, or TXT).
    chunk_size : int
        Target chunk size in characters.
    chunk_overlap : int
        Overlap between consecutive chunks.
    extra_metadata : dict or None
        Extra metadata merged into each chunk.

    Returns
    -------
    List[Chunk]
        Ready-to-embed chunks.
    """
    # Import here to avoid circular import at module level
    from core.parser import parse_document  # noqa: PLC0415

    pages = parse_document(file_path)
    return chunk_documents(
        pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        extra_metadata=extra_metadata,
    )