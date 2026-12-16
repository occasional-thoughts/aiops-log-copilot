"""Does the word-feature gain on BGL (scripts/bgl_semantic.py) hold at other points in time?

    python scripts/bgl_semantic_rolling.py
Seven rolling origins as in scripts/forest_window.py: train on everything before the origin, choose the cut-off on the next
10% of windows, score the 10% after that. Only gradient boosting is compared (existing features against the same plus
words), because it is the model that gained on the standard split. Origins were fixed beforehand (the same seven).
Writes reports/bgl_semantic_rolling.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import sparse

from aiops import bgl, evaluate, models, sessions
from aiops.config import DATA, REPORTS

BGL_LOG = DATA / "raw" / "BGL" / "BGL.log"
ORIGINS = (0.20, 0.30, 0.45, 0.52, 0.60, 0.68, 0.75)
WINDOW = 0.10


def main() -> None:
    with open(BGL_LOG, errors="replace") as h:
        events, blocks, templates, y, _ = bgl.read_log(h, 100)
    with open(BGL_LOG, errors="replace") as h:
        words, _ = bgl.read_words(h, 100)
    words.data = np.log1p(words.data)
    s = sessions.build(events, blocks, len(templates))
    order = np.argsort(s.start, kind="stable")
    n = len(order)
    base = sparse.csr_matrix(models.features(s, None, duration=False).to_numpy(dtype=np.float32))
    both = sparse.hstack([base, words]).tocsr()
    rows = []
    for origin in ORIGINS:
        a, b, c = int(origin * n), int((origin + WINDOW) * n), int((origin + 2 * WINDOW) * n)
        train, val, test = order[:a], order[a:b], order[b:c]
        row = {"origin": origin, "test_anomaly_rate": float(y[test].mean()), "train_anomaly_rate": float(y[train].mean())}
        if y[train].sum() == 0 or y[val].sum() == 0 or y[test].sum() == 0:
            row["skipped"] = "no anomalies in a part"
            rows.append(row)
            print(f"origin {origin:.2f} skipped (no anomalies in a part)", flush=True)
            continue
        for name, X in (("existing features", base), ("with words", both)):
            booster = models.fit_lgbm(X[train], y[train], X[val], y[val])
            v, t = booster.predict(X[val]), booster.predict(X[test])
            cut = evaluate.best_cut(y[val], v)
            r = evaluate.report(y[test], t, cut)
            row[name] = {k: r[k] for k in ("f1", "precision", "recall", "average_precision")}
        rows.append(row)
        print(f"origin {origin:.2f} test anomaly rate {row['test_anomaly_rate']:.3f}  existing F1 {row['existing features']['f1']:.3f}  with words F1 {row['with words']['f1']:.3f}", flush=True)
    done = [r for r in rows if "with words" in r]
    summary = {k: {"f1_mean": float(np.mean([r[k]["f1"] for r in done])), "f1_min": float(np.min([r[k]["f1"] for r in done])), "origins": len(done)}
               for k in ("existing features", "with words")}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "bgl_semantic_rolling.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
