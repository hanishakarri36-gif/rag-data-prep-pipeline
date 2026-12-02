"""Governed data preparation for retrieval-augmented generation (RAG).

Steps: load -> redact PII -> heading-aware chunking -> metadata + content hash
-> embed -> index -> access-filtered retrieval -> retrieval evaluation.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import yaml

log = logging.getLogger("ragprep")

# ---------------------------------------------------------------- PII redaction
PII_PATTERNS: dict[str, re.Pattern] = {
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    "PHONE": re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"),
    "MEMBER_ID": re.compile(r"\bM\d{5,}\b"),
}
NAME_AFTER_MEMBER = re.compile(r"(member\s+)([A-Z][a-z]+\s+[A-Z][a-z]+)")


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Replace PII with typed placeholders; return redacted text and counts per type."""
    counts: dict[str, int] = {}
    for label, pat in PII_PATTERNS.items():
        text, n = pat.subn(f"[{label}]", text)
        if n:
            counts[label] = n
    text, n = NAME_AFTER_MEMBER.subn(r"\1[NAME]", text)
    if n:
        counts["NAME"] = n
    return text, counts


# ---------------------------------------------------------------- documents and chunks
@dataclass
class Document:
    doc_id: str
    title: str
    access: list[str]
    body: str
    source_path: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    access: list[str]
    content_hash: str
    pii_redactions: dict[str, int] = field(default_factory=dict)


def load_document(path: Path) -> Document:
    raw = path.read_text()
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if not m:
        raise ValueError(f"{path}: missing front-matter with doc_id/title/access")
    meta = yaml.safe_load(m.group(1))
    for key in ("doc_id", "title", "access"):
        if key not in meta:
            raise ValueError(f"{path}: front-matter missing '{key}'")
    return Document(meta["doc_id"], meta["title"], list(meta["access"]), m.group(2), str(path))


def chunk_document(doc: Document, max_words: int = 80, overlap: int = 15) -> list[Chunk]:
    """Split on '## ' headings, then window long sections with word overlap.

    The section heading is prepended to every chunk so each chunk is
    self-describing when retrieved on its own.
    """
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    chunks: list[Chunk] = []
    for block in re.split(r"\n(?=## )", doc.body):
        lines = block.strip().splitlines()
        if not lines or not lines[0].startswith("## "):
            continue  # skip H1 / preamble
        section = lines[0][3:].strip()
        words = " ".join(lines[1:]).split()
        step = max_words - overlap
        for i, start in enumerate(range(0, max(len(words) - overlap, 1), step)):
            body, counts = redact(" ".join(words[start:start + max_words]))
            text = f"{doc.title} > {section}: {body}"
            h = hashlib.sha256(text.encode()).hexdigest()
            chunks.append(Chunk(f"{doc.doc_id}#{_slug(section)}-{i}", doc.doc_id, doc.title, section, text,
                                doc.access, h, counts))
    return chunks


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


# ---------------------------------------------------------------- embeddings
class Embedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Local, dependency-light stand-in for a hosted embedding model.

    Swap in any class with the same `fit`/`encode` interface (e.g., a
    sentence-transformer or a cloud embedding endpoint) without touching the
    rest of the pipeline.
    """

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")

    def fit(self, texts: list[str]) -> None:
        self.vec.fit(texts)

    def encode(self, texts: list[str]) -> np.ndarray:
        m = self.vec.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)


# ---------------------------------------------------------------- index
class VectorIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        embedder.fit([c.text for c in chunks])
        self.matrix = embedder.encode([c.text for c in chunks])

    def search(self, query: str, k: int = 3, role: str | None = None) -> list[tuple[Chunk, float]]:
        """Cosine search restricted to chunks the caller's role may read."""
        allowed = np.array([role is None or role in c.access for c in self.chunks])
        if not allowed.any():
            return []
        scores = self.matrix @ self.embedder.encode([query])[0]
        scores = np.where(allowed, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top if np.isfinite(scores[i])]

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "embeddings.npy", self.matrix)
        with open(out_dir / "chunks.jsonl", "w") as fh:
            fh.writelines(json.dumps(asdict(c)) + "\n" for c in self.chunks)


# ---------------------------------------------------------------- incremental build + evaluation
def build_chunks(doc_dir: Path, manifest_path: Path | None = None) -> tuple[list[Chunk], dict]:
    """Chunk every document; report which chunks are new/changed vs the last manifest."""
    chunks = [c for p in sorted(doc_dir.glob("*.md")) for c in chunk_document(load_document(p))]
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids; check for repeated section headings")
    previous = json.loads(manifest_path.read_text()) if manifest_path and manifest_path.exists() else {}
    current = {c.chunk_id: c.content_hash for c in chunks}
    stats = {
        "chunks": len(chunks),
        "new_or_changed": sum(previous.get(k) != v for k, v in current.items()),
        "removed": len(set(previous) - set(current)),
        "pii_redactions": sum(sum(c.pii_redactions.values()) for c in chunks),
    }
    if manifest_path:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(current, indent=1))
    return chunks, stats


def evaluate(index: VectorIndex, questions_path: Path, k: int = 3) -> dict:
    rows = [json.loads(line) for line in questions_path.read_text().splitlines() if line.strip()]
    hits, rr = 0, 0.0
    misses = []
    for q in rows:
        results = index.search(q["question"], k=k)
        ranks = [i for i, (c, _) in enumerate(results, 1)
                 if c.doc_id == q["expected_doc"] and c.section == q["expected_section"]]
        if ranks:
            hits += 1
            rr += 1 / ranks[0]
        else:
            misses.append(q["question"])
    n = len(rows)
    return {"questions": n, f"recall@{k}": round(hits / n, 3), "mrr": round(rr / n, 3), "misses": misses}
