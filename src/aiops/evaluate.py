"""Scoring for a rare-anomaly problem.

Only about 3 in 100 sessions are anomalous in the usual HDFS data, so accuracy would look great for a model that
always says "normal". Precision, recall and F1 on the anomaly class are reported instead, plus average precision,
which does not depend on where the cut-off is drawn.
"""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def precision_recall_f1(truth: np.ndarray, flagged: np.ndarray) -> dict:
    hit = float(((flagged == 1) & (truth == 1)).sum())
    precision = hit / max(float(flagged.sum()), 1.0)
    recall = hit / max(float((truth == 1).sum()), 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1, "flagged": int(flagged.sum())}


def best_cut(truth: np.ndarray, score: np.ndarray) -> float:
    """The score above which a session is flagged, chosen to give the best F1 on the data passed in.
    Pass validation data, never test data."""
    precision, recall, cuts = precision_recall_curve(truth, score)       # every possible cut-off, exactly
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(cuts[int(np.argmax(f1))])


def report(truth: np.ndarray, score: np.ndarray, cut: float) -> dict:
    out = precision_recall_f1(truth, score >= cut)
    out["average_precision"] = float(average_precision_score(truth, score))
    out["auc"] = float(roc_auc_score(truth, score)) if 0 < truth.sum() < len(truth) else float("nan")
    out["cut"] = cut
    out["sessions"] = int(len(truth))
    out["anomalies"] = int(truth.sum())
    return out


def bootstrap(truth: np.ndarray, score: np.ndarray, cut: float, rounds: int = 300, seed: int = 0) -> dict:
    """95% intervals for precision, recall, F1 and average precision, from resampling the sessions.

    The interval is about sampling noise in this one test set. It says nothing about drift or about other clusters.
    """
    rng = np.random.default_rng(seed)
    n = len(truth)
    draws = {"precision": [], "recall": [], "f1": [], "average_precision": []}
    for _ in range(rounds):
        pick = rng.integers(0, n, n)
        t, s = truth[pick], score[pick]
        if t.sum() == 0:
            continue
        r = precision_recall_f1(t, s >= cut)
        for k in ("precision", "recall", "f1"):
            draws[k].append(r[k])
        draws["average_precision"].append(float(average_precision_score(t, s)))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}
