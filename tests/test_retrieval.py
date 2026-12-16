import sys
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import retrieval

DOCS = ["connection reset by peer on the network", "socket timeout waiting for the channel", "block deleted but not found in the map"]


def test_tfidf_ranks_the_document_sharing_the_rare_words_first():
    index = retrieval.TfIdf(DOCS)
    assert int(np.argmax(index.scores("the peer reset my connection"))) == 0
    assert int(np.argmax(index.scores("timeout on the socket"))) == 1


def test_words_split_camel_case_and_drop_stop_words():
    assert retrieval.words("SocketTimeoutException in the channel") == ["socket", "timeout", "exception", "channel"]


def test_embeddings_are_used_when_available():
    vectors = np.eye(3, dtype=np.float32)
    embedder = lambda texts: np.tile(vectors[2], (len(texts), 1)) if len(texts) == 1 else vectors
    r = retrieval.Retriever(DOCS, embedder=embedder)
    assert r.search("anything", 1)[0]["doc"] == 2 and r.last_method == "embedding"


def test_falls_back_to_tfidf_when_the_model_server_is_down():
    def down(texts):
        raise httpx.ConnectError("no server")

    r = retrieval.Retriever(DOCS, embedder=down)
    result = r.search("socket timeout", 1)
    assert result[0]["doc"] == 1 and r.last_method == "tfidf"


def test_hybrid_returns_k_results_in_order():
    vectors = np.eye(3, dtype=np.float32)
    r = retrieval.Retriever(DOCS, embedder=lambda t: vectors if len(t) > 1 else vectors[[0]], vectors=vectors)
    result = r.search("reset connection", 2, method="hybrid")
    assert len(result) == 2 and result[0]["score"] >= result[1]["score"]


def test_documents_include_the_note():
    d = retrieval.documents(["PacketResponder <NUM> for block <BLK> terminating"])
    assert "normal flow" in d[0] and "block" in d[0] and "<" not in d[0]
