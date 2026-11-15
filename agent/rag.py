"""Retrieval-Augmented Generation over PDF maintenance manuals.

* Section-aware chunking that keeps page numbers and section titles (provenance for citations).
* Hybrid retrieval: BM25 (lexical, strong for exact alarm codes - see Paper 4) fused with dense
  embeddings (fastembed BAAI/bge-small-en-v1.5) via reciprocal-rank fusion. Falls back to
  BM25-only when the embedding model is unavailable (e.g. offline).
* Metadata filter on machine model so an HMC-500 asset does not get VMC-850 procedures.
"""
from __future__ import annotations

import hashlib
import pickle
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from agent.config import INDEX_DIR, MANUALS_DIR

HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z][A-Za-z].{2,90})$")
CODE = re.compile(r"ALM-\d{4}")
MODEL_RX = re.compile(r"\b(VMC-850|HMC-500)\b")
TOKEN = re.compile(r"[a-z0-9]+(?:-[0-9]+)?")
MAX_CHARS = 2600
CHUNKER_VERSION = "v2"


@dataclass
class Chunk:
    chunk_id: str
    doc: str
    doc_title: str
    model: str | None
    page: int
    section: str
    text: str
    codes: list[str] = field(default_factory=list)


def _tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def _doc_model(path: Path, first_page: str) -> str | None:
    m = MODEL_RX.search(path.name) or re.search(r"Applies to machine model (\S+)", first_page)
    return m.group(1) if m else None


def chunk_pdf(path: Path) -> list[Chunk]:
    reader = PdfReader(str(path))
    pages = [(p.extract_text() or "") for p in reader.pages]
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else path.stem)
    model = _doc_model(path, pages[0] if pages else "")
    stem = re.sub(r"[^A-Za-z0-9]", "", path.stem)[:10].upper()
    chunks: list[Chunk] = []
    current_section = "Front matter"
    for pno, text in enumerate(pages, start=1):
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        blocks: list[tuple[str, list[str]]] = []
        sec, buf = current_section, []
        for ln in lines:
            h = HEADING.match(ln)
            if h and len(ln) < 95 and not ln.endswith("."):
                if buf:
                    blocks.append((sec, buf))
                sec, buf = ln, [ln]
            else:
                buf.append(ln)
        if buf:
            blocks.append((sec, buf))
        current_section = sec
        for sec_title, blines in blocks:
            body = "\n".join(blines)
            parts = [body[i:i + MAX_CHARS] for i in range(0, len(body), MAX_CHARS - 200)] or [body]
            for part in parts:
                if len(part.strip()) < 40:
                    continue
                cid = f"{stem}-p{pno}-{len([c for c in chunks if c.page == pno]) + 1}"
                chunks.append(Chunk(cid, path.name, title, model, pno, sec_title, part,
                                    sorted(set(CODE.findall(sec_title + " " + part[:300])))))
    return chunks


class _Dense:
    """Lazy fastembed wrapper; disabled transparently if the model cannot be loaded."""

    def __init__(self) -> None:
        self.model = None
        self.error: str | None = None

    def load(self) -> bool:
        if self.model is not None:
            return True
        if self.error:
            return False
        try:
            from fastembed import TextEmbedding
            self.model = TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=str(INDEX_DIR / "models"))
            return True
        except Exception as exc:  # offline / download blocked
            self.error = str(exc)[:200]
            return False

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)


class ManualIndex:
    def __init__(self, use_dense: bool = True) -> None:
        self.use_dense = use_dense
        self.chunks: list[Chunk] = []
        self.bm25: BM25Okapi | None = None
        self.vectors: np.ndarray | None = None
        self.dense = _Dense()
        self._lock = threading.Lock()
        self.signature = ""

    # ------------------------------------------------------------------ build
    @staticmethod
    def _signature() -> str:
        h = hashlib.sha1()
        for p in sorted(MANUALS_DIR.glob("*.pdf")):
            h.update(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}".encode())
        return h.hexdigest()[:16]

    def build(self, force: bool = False) -> "ManualIndex":
        with self._lock:
            sig = self._signature()
            cache = INDEX_DIR / f"manuals_{CHUNKER_VERSION}_{sig}_{int(self.use_dense)}.pkl"
            if not force and cache.exists():
                data = pickle.loads(cache.read_bytes())
                self.chunks, self.vectors = data["chunks"], data["vectors"]
            else:
                self.chunks = [c for p in sorted(MANUALS_DIR.glob("*.pdf")) for c in chunk_pdf(p)]
                self.vectors = None
                if self.use_dense and self.chunks and self.dense.load():
                    self.vectors = self.dense.embed([f"{c.section}\n{c.text}" for c in self.chunks])
                cache.write_bytes(pickle.dumps({"chunks": self.chunks, "vectors": self.vectors}))
            self.bm25 = BM25Okapi([_tokens(c.section + " " + c.text) for c in self.chunks]) if self.chunks else None
            self.signature = sig
        return self

    @property
    def mode(self) -> str:
        return "hybrid (BM25 + dense bge-small, RRF)" if self.vectors is not None else "lexical (BM25)"

    # ------------------------------------------------------------------ search
    def search(self, query: str, model: str | None = None, alarm_code: str | None = None, k: int = 4) -> list[dict]:
        if not self.chunks or self.bm25 is None:
            return []
        q = f"{alarm_code or ''} {query}".strip()
        idx = np.arange(len(self.chunks))
        if model:
            idx = np.array([i for i in idx if self.chunks[i].model in (model, None)])
        if len(idx) == 0:
            return []

        bm = np.asarray(self.bm25.get_scores(_tokens(q)))[idx]
        ranks = {int(i): r for r, i in enumerate(idx[np.argsort(-bm)])}
        fused = {int(i): 1.0 / (60 + ranks[int(i)]) for i in idx}
        if self.vectors is not None and self.dense.load():
            qv = self.dense.embed([q])[0]
            sims = self.vectors[idx] @ qv
            for r, i in enumerate(idx[np.argsort(-sims)]):
                fused[int(i)] += 1.0 / (60 + r)
        if alarm_code:
            for i in idx:
                if alarm_code in self.chunks[int(i)].codes:
                    fused[int(i)] += 0.05      # exact-code boost
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        out = []
        for i in top:
            c = self.chunks[i]
            out.append({"chunk_id": c.chunk_id, "doc": c.doc, "model": c.model, "page": c.page,
                        "section": c.section, "score": round(float(fused[i]), 4), "codes": c.codes, "text": c.text})
        return out


_INDEX: ManualIndex | None = None
_INDEX_LOCK = threading.Lock()


def get_index(use_dense: bool | None = None) -> ManualIndex:
    global _INDEX
    from agent.config import get_settings
    dense = get_settings().use_dense_embeddings if use_dense is None else use_dense
    with _INDEX_LOCK:
        if _INDEX is None or _INDEX.use_dense != dense or _INDEX.signature != ManualIndex._signature():
            _INDEX = ManualIndex(use_dense=dense).build()
    return _INDEX
