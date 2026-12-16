"""Local retrieval over your own documents (fab notes, datasheets, papers as text or PDF).

TF-IDF with query decomposition (one sub-query per spec) and a corrective step: chunks below a
relevance threshold are dropped instead of being handed to the planner as if they were evidence.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9.\-]+|\d+(?:\.\d+)?")


def _tok(text: str) -> list[str]:
    return [t.lower() for t in TOKEN.findall(text)]


def _read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            return ""
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(errors="replace")


class LocalRAG:
    def __init__(self, docs_dir: str | None, chunk_words: int = 180, min_score: float = 0.08):
        self.chunks: list[dict] = []
        self.min_score = min_score
        if docs_dir and Path(docs_dir).exists():
            for p in sorted(Path(docs_dir).rglob("*")):
                if p.suffix.lower() in (".md", ".txt", ".pdf") and p.is_file():
                    words = _read(p).split()
                    for i in range(0, len(words), chunk_words):
                        self.chunks.append({"source": str(p), "text": " ".join(words[i:i + chunk_words])})
        self.df = Counter()
        self.vecs = []
        for c in self.chunks:
            tf = Counter(_tok(c["text"]))
            self.df.update(tf.keys())
            self.vecs.append(tf)
        n = max(len(self.chunks), 1)
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in self.df.items()}

    def _vec(self, tf: Counter) -> dict:
        v = {t: c * self.idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def search(self, query: str, k: int = 4) -> list[dict]:
        if not self.chunks:
            return []
        q = self._vec(Counter(_tok(query)))
        scored = []
        for c, tf in zip(self.chunks, self.vecs):
            v = self._vec(tf)
            s = sum(q[t] * v.get(t, 0.0) for t in q)
            if s >= self.min_score:
                scored.append({**c, "score": round(s, 3)})
        return sorted(scored, key=lambda r: -r["score"])[:k]

    def context_for(self, cfg) -> dict:
        s = cfg.specs
        hosts = " ".join(cfg.design_space.hosts)
        queries = [f"dielectric constant permittivity {hosts}",
                   f"band gap band offset silicon {hosts}",
                   f"oxygen vacancy diffusion anneal {hosts}",
                   f"ALD precursor deposition temperature window {hosts}",
                   f"phase stability crystallization dopant {hosts}"]
        hits, seen = [], set()
        for q in queries:
            for h in self.search(q, k=2):
                key = (h["source"], h["text"][:60])
                if key not in seen:
                    seen.add(key)
                    hits.append({"query": q, "source": h["source"], "score": h["score"], "text": h["text"][:700]})
        return {"literature": hits, "retrieval_confident": bool(hits),
                "note": "" if hits else "no local document cleared the relevance threshold"}
