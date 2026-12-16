"""Find the runbook entries that fit a plain-language description of a symptom.

Documents are the message types of the system, each with its handwritten note (what it means, what to check).
Two ways to rank them for a query: TF-IDF over words (no model needed, always available), and embeddings from a local
model (`bge-m3` through Ollama) compared by cosine similarity. `Retriever` uses the embeddings when it can and falls
back to TF-IDF when the model server is unreachable. The documents are fixed and handwritten, so nothing from a log
reaches the ranking at query time.
"""

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

import httpx
import numpy as np

from aiops import runbook

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.environ.get("AIOPS_EMBED", "bge-m3")
WORD = re.compile(r"[a-z]+")
STOP = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "was", "it", "by", "with", "that", "this", "as", "at", "be", "from"}


def documents(templates: list[str]) -> list[str]:
    out = []
    for t in templates:
        note = runbook.lookup(t)
        out.append(f"{t.replace('<BLK>', 'block').replace('<IP>', 'host').replace('<NUM>', '').replace('<PATH>', 'path')}. "
                   f"{note.category}: {note.meaning} {note.check}")
    return out


def words(text: str) -> list[str]:
    return [w for w in WORD.findall(re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower().replace("_", " ")) if w not in STOP]


class TfIdf:
    def __init__(self, docs: list[str]):
        self.tokens = [Counter(words(d)) for d in docs]
        df = Counter(w for t in self.tokens for w in t)
        n = len(docs)
        self.idf = {w: math.log((n + 1) / (c + 0.5)) + 1 for w, c in df.items()}
        self.norms = [math.sqrt(sum((c * self.idf[w]) ** 2 for w, c in t.items())) or 1.0 for t in self.tokens]

    def scores(self, query: str) -> np.ndarray:
        q = Counter(w for w in words(query) if w in self.idf)
        qn = math.sqrt(sum((c * self.idf[w]) ** 2 for w, c in q.items())) or 1.0
        return np.array([sum(c * self.idf[w] * t.get(w, 0) * self.idf[w] for w, c in q.items()) / (qn * norm)
                         for t, norm in zip(self.tokens, self.norms)])


def embed(texts: list[str], client: httpx.Client | None = None) -> np.ndarray:
    client = client or httpx.Client(base_url=OLLAMA_URL, timeout=120)
    response = client.post("/api/embed", json={"model": EMBED_MODEL, "input": texts})
    response.raise_for_status()
    vectors = np.array(response.json()["embeddings"], dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


@dataclass
class Retriever:
    docs: list[str]
    embedder: object = embed                      # function: list of texts -> array of unit vectors
    vectors: np.ndarray | None = None
    tfidf: TfIdf = field(init=False)
    last_method: str = field(default="tfidf", init=False)

    def __post_init__(self):
        self.tfidf = TfIdf(self.docs)
        if self.vectors is None and self.embedder is not None:
            try:
                self.vectors = self.embedder(self.docs)
            except (httpx.HTTPError, ValueError, KeyError):
                self.vectors = None

    def scores(self, query: str, method: str = "auto") -> np.ndarray:
        if method in ("auto", "embedding") and self.vectors is not None:
            try:
                self.last_method = "embedding"
                return self.vectors @ self.embedder([query])[0]
            except (httpx.HTTPError, ValueError, KeyError):
                pass
        self.last_method = "tfidf"
        return self.tfidf.scores(query)

    def hybrid(self, query: str) -> np.ndarray:
        """Reciprocal-rank fusion of both rankings."""
        fused = np.zeros(len(self.docs))
        for scores in (self.tfidf.scores(query), self.scores(query, "embedding")):
            for rank, j in enumerate(np.argsort(-scores)):
                fused[j] += 1.0 / (60 + rank)
        return fused

    def search(self, query: str, k: int = 3, method: str = "auto") -> list[dict]:
        scores = self.hybrid(query) if method == "hybrid" else self.scores(query, method)
        return [{"doc": int(j), "score": float(scores[j]), "text": self.docs[j]} for j in np.argsort(-scores)[:k]]
