"""Internal document retrieval: a small BM25 search over ``knowledge_base/``.

Supports Markdown, plain text and PDF. Files are split into chunks at headings and blank
lines (~900 characters), and chunks are ranked with BM25, the classic keyword-relevance formula
used by search engines. It needs no embedding model or vector database, which keeps the
project light; swapping in embeddings is listed as an improvement.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    """a an and are as at be by for from has have how in is it its of on or our that the
their this to was were what when where which who why will with we you your do does""".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stop-words."""
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def stem(token: str) -> str:
    """Tiny suffix-stripping stemmer so that cause / causes / caused all match.

    Deliberately simple (not Porter): good enough for keyword search over short documents.
    """
    t = token
    if len(t) <= 3 or t.isdigit():
        return t
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if t.endswith(suffix) and not t.endswith("ss") and len(t) - len(suffix) >= 3:
            t = t[: -len(suffix)] + repl
            break
    if t.endswith("e") and len(t) > 3:
        t = t[:-1]
    return t


@dataclass
class Chunk:
    doc: str
    heading: str
    text: str
    doc_title: str = ""  # the document's first heading, indexed with every chunk


def _read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_text(doc: str, text: str, max_chars: int = 900) -> list[Chunk]:
    """Split on Markdown headings / blank lines, then pack paragraphs up to ``max_chars``."""
    chunks: list[Chunk] = []
    heading, buf = doc, ""
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        if block.startswith("#"):
            if buf:
                chunks.append(Chunk(doc, heading, buf.strip()))
                buf = ""
            first, _, rest = block.partition("\n")
            heading = first.lstrip("# ").strip()
            block = rest.strip()
            if not block:
                continue
        if buf and len(buf) + len(block) > max_chars:
            chunks.append(Chunk(doc, heading, buf.strip()))
            buf = ""
        buf += block + "\n\n"
    if buf.strip():
        chunks.append(Chunk(doc, heading, buf.strip()))
    title = next((c.heading for c in chunks if c.heading != doc), doc)
    for c in chunks:
        c.doc_title = title
    return chunks


class KnowledgeBase:
    """Loads all documents once (lazily) and answers BM25 queries."""

    SUFFIXES = {".md", ".txt", ".pdf"}

    def __init__(self, folder: Path, k1: float = 1.2, b: float = 0.5) -> None:
        self.folder = Path(folder)
        self.k1, self.b = k1, b
        self._chunks: list[Chunk] | None = None

    def _load(self) -> None:
        self._chunks = []
        if self.folder.is_dir():
            for path in sorted(self.folder.rglob("*")):
                if path.suffix.lower() in self.SUFFIXES and path.name.lower() != "readme.md":
                    self._chunks += chunk_text(path.name, _read(path))
        # Each chunk is indexed with its document title and section heading, so a chunk is
        # found even when its own text doesn't repeat the subject (e.g. "Line 3").
        self._tokens = [tokenize(f"{c.doc_title} {c.heading} {c.text}") for c in self._chunks]
        self._tf = [Counter(t) for t in self._tokens]
        n = len(self._tokens) or 1
        self._avgdl = sum(map(len, self._tokens)) / n
        df = Counter(term for toks in self._tokens for term in set(toks))
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Top-``k`` chunks as ``{title, url, text}`` (url = ``kb://file#heading``)."""
        if self._chunks is None:
            self._load()
        q = tokenize(query)
        scored = []
        for i, tf in enumerate(self._tf):
            dl = len(self._tokens[i])
            s = sum(
                self._idf.get(t, 0.0)
                * tf[t]
                * (self.k1 + 1)
                / (tf[t] + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
                for t in q
                if t in tf
            )
            if s > 0:
                scored.append((s, i))
        out = []
        for _, i in sorted(scored, reverse=True)[:k]:
            c = self._chunks[i]
            anchor = re.sub(r"[^a-z0-9]+", "-", c.heading.lower()).strip("-")
            out.append(
                {
                    "title": f"{c.doc} › {c.heading}",
                    "url": f"kb://{c.doc}#{anchor}",
                    "text": c.text[:1200],
                }
            )
        return out
