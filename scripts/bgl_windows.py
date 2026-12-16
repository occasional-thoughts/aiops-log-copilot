"""BGL: choose the window size and the way surprises are combined, using VALIDATION data only.

    python scripts/bgl_windows.py

Why this exists: the first BGL run used windows of 100 lines but the sequence model reads at most 60 events, so it never
saw the last 40 lines of any window. This script fixes the read length to the window and then compares window sizes.
Window sizes change what counts as anomalous, so F1 and AP are not comparable across them. The comparison uses ROC AUC
(which does not depend on the base rate) and the lift of average precision over the base rate. Nothing here touches the
test part. Writes reports/bgl_windows.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from aiops import bgl, models, sequence, sessions
from aiops.config import DATA, REPORTS, SPLIT

BGL_LOG = DATA / "raw" / "BGL" / "BGL.log"


def evaluate_window(window: int) -> dict:
    with open(BGL_LOG, errors="replace") as handle:
        events, blocks, templates, labels, _ = bgl.read_log(handle, window)
    k = len(templates)
    s = sessions.build(events, blocks, k)
    train, val, _test = sessions.split_by_time(s.start, SPLIT)
    y = labels
    base = float(y[val].mean())

    def row(score):
        return {"auc": float(roc_auc_score(y[val], score)), "ap": float(average_precision_score(y[val], score)),
                "ap_lift": float(average_precision_score(y[val], score) / base)}

    x = {n: models.features(s, p, duration=False) for n, p in (("train", train), ("val", val))}
    out = {"windows": len(s), "base_rate_val": base, "templates": k}
    out["keyword rule"] = row(models.rule_score(s, val))
    out["isolation forest"] = row(models.isolation_score(models.fit_isolation_forest(x["train"]), x["val"]))
    out["gradient boosting"] = row(models.fit_lgbm(x["train"], y[train], x["val"], y[val]).predict(x["val"]))
    normal_train, normal_val = train[y[train] == 0], val[y[val] == 0]
    net = sequence.fit(sequence.encode(s, normal_train, k, window), sequence.encode(s, normal_val, k, window), k, log=lambda m: None)
    for name, score in sequence.scores(net, *sequence.encode(s, val, k, window)).items():
        out[f"sequence: {name}"] = row(score)
    return out


def main() -> None:
    windows = [int(w) for w in sys.argv[1:]] or [20, 50, 100]
    path = REPORTS / "bgl_windows.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    for window in windows:
        print(f"window {window} ...", flush=True)
        result[str(window)] = evaluate_window(window)
        for name, r in result[str(window)].items():
            if isinstance(r, dict):
                print(f"  {name:34s} AUC {r['auc']:.3f}  AP {r['ap']:.3f}  lift {r['ap_lift']:.2f}", flush=True)
        REPORTS.mkdir(exist_ok=True)
        path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
