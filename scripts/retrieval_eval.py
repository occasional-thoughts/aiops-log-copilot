"""Does the runbook search return the right message type for a plain-language symptom?

    python scripts/retrieval_eval.py     # needs Ollama running with bge-m3 for the embedding rows
30 queries I wrote by hand, each with the set of message types that count as right (judged from the template list).
The queries were written by the person who built the documents, so wording overlap is likely: treat the numbers as
a sanity check on a small set, not a benchmark. The first 18 queries are paraphrases of a symptom; 19-26 ask about
normal behaviour; 27-30 reuse the log's own keywords.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aiops import retrieval
from aiops.config import META, REPORTS

QUERIES = [
    ("datanode dropped the connection abruptly while writing a block", {18, 19, 32, 37}),
    ("target machine cannot be reached over the network", {49}),
    ("the peer did not answer within the time limit while receiving data", {13, 21, 38, 39, 46}),
    ("a replication request was never completed", {45}),
    ("the client stopped sending data halfway through a block", {14, 15, 23, 24, 30, 50, 52, 53}),
    ("a thread was cancelled in the middle of a transfer", {25, 40, 41, 43, 47}),
    ("the same block was reported twice", {20, 51}),
    ("a block was deleted but the node had no record of it", {34}),
    ("a block that belongs to no file is still queued for copying", {44, 35}),
    ("write refused because the block already exists and is valid", {31}),
    ("the next node in the write pipeline failed", {27}),
    ("a read request failed while sending a block to a client", {36}),
    ("the write was reopened to resume after a failure", {42, 17, 26}),
    ("an empty network packet arrived for a block", {17}),
    ("the stream was closed unexpectedly", {53}),
    ("writing to a pipe whose reader has gone", {30, 50, 52}),
    ("waiting for input or output on a channel was interrupted", {22, 28, 29, 48}),
    ("copying a block to another node failed because the other side reset", {32}),
    ("what does a normal block write look like", {0, 1, 2, 3, 4, 5}),
    ("the namenode asked another node to copy a block", {8, 10}),
    ("a block was served to a reader", {9}),
    ("checksum verification passed", {12}),
    ("a block was removed from disk", {16, 33}),
    ("the offset of the block file was changed", {26}),
    ("a thread was started to move a block to another node", {7, 11}),
    ("a block finished and was sent on to another node", {6}),
    ("socket timed out waiting for the channel to be ready for write", {21, 38, 39, 46}),
    ("no route to host", {49}),
    ("closed by interrupt exception while receiving a block", {40, 41, 43}),
    ("end of file while reading the stream", {14, 23, 24}),
]


def metrics(rankings, group):
    rows = [(r, rel) for (q, rel), r in zip(QUERIES, rankings)][group]
    top1 = np.mean([r[0] in rel for r, rel in rows])
    top3 = np.mean([bool(set(r[:3]) & rel) for r, rel in rows])
    mrr = np.mean([next((1 / (i + 1) for i, d in enumerate(r) if d in rel), 0.0) for r, rel in rows])
    return {"hit_at_1": float(top1), "hit_at_3": float(top3), "mrr": float(mrr), "queries": len(rows)}


def main() -> None:
    templates = json.loads(META.read_text())["templates"]
    r = retrieval.Retriever(retrieval.documents(templates))
    have_embeddings = r.vectors is not None
    methods = {"tfidf": lambda q: np.argsort(-r.tfidf.scores(q))}
    if have_embeddings:
        methods["embedding (bge-m3)"] = lambda q: np.argsort(-r.scores(q, "embedding"))
        methods["hybrid"] = lambda q: np.argsort(-r.hybrid(q))
    else:
        print("embedding model not reachable: only TF-IDF was evaluated")
    out = {"queries": len(QUERIES), "embeddings_available": have_embeddings}
    groups = {"all": slice(0, 30), "paraphrase (1-18)": slice(0, 18), "normal behaviour (19-26)": slice(18, 26), "log keywords (27-30)": slice(26, 30)}
    for name, rank in methods.items():
        rankings = [list(rank(q)) for q, _ in QUERIES]
        out[name] = {g: metrics(rankings, sl) for g, sl in groups.items()}
        a = out[name]["all"]
        print(f"{name:20s} hit@1 {a['hit_at_1']:.2f}  hit@3 {a['hit_at_3']:.2f}  MRR {a['mrr']:.2f}   paraphrase hit@3 {out[name]['paraphrase (1-18)']['hit_at_3']:.2f}")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "retrieval_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
