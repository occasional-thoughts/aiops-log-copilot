"""Rolling-origin evaluation: several train / validation / test windows through time, not one.

    python scripts/rolling.py        # trains the sequence model once per fold, so it takes a while
Each fold trains on everything before its validation window, picks cut-offs on the validation window, and scores the
window after it once. Sessions are ordered by start time. The sequence model is scored by its biggest-surprise
variant in every fold, the variant chosen on validation in the main run, so nothing is chosen on test here.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aiops import evaluate, models, parse, sequence, sessions
from aiops.config import EVENTS, META, RAW, REPORTS

ORIGINS = (0.30, 0.45, 0.60, 0.75)      # where each fold's validation window starts, as a share of the sessions
WINDOW = 0.10                           # validation and test windows are each this share of the sessions


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    k = len(templates)
    s = sessions.build(events, blocks, k)
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    order = np.argsort(s.start, kind="stable")
    n = len(order)
    rows = []
    for origin in ORIGINS:
        t0 = time.time()
        a, b, c = int(origin * n), int((origin + WINDOW) * n), int((origin + 2 * WINDOW) * n)
        train, val, test = order[:a], order[a:b], order[b:c]
        fold = {"train_sessions": len(train), "test_anomaly_rate": float(y[test].mean()), "test_anomalies": int(y[test].sum()),
                "test_starts_at_share": origin + WINDOW}
        x = {name: models.features(s, part, duration=False) for name, part in (("train", train), ("val", val), ("test", test))}
        results = {}

        def record(name, val_score, test_score, cut=None):
            cut = evaluate.best_cut(y[val], val_score) if cut is None else cut
            r = evaluate.report(y[test], test_score, cut)
            r["flagged_share_val"], r["flagged_share_test"] = float((val_score >= cut).mean()), float((test_score >= cut).mean())
            results[name] = r

        record("keyword rule", models.rule_score(s, val), models.rule_score(s, test), 0.5)
        forest = models.fit_isolation_forest(x["train"])
        record("isolation forest, no duration", models.isolation_score(forest, x["val"]), models.isolation_score(forest, x["test"]))
        booster = models.fit_lgbm(x["train"], y[train], x["val"], y[val])
        record("gradient boosting", booster.predict(x["val"]), booster.predict(x["test"]))
        normal_train, normal_val = train[y[train] == 0], val[y[val] == 0]
        net = sequence.fit(sequence.encode(s, normal_train, k), sequence.encode(s, normal_val, k), k, log=lambda m: None)
        got = {name: sequence.scores(net, *sequence.encode(s, part, k))["biggest surprise"] for name, part in (("val", val), ("test", test))}
        record("sequence model (biggest surprise)", got["val"], got["test"])
        fold["models"] = results
        rows.append(fold)
        print(f"origin {origin:.2f}: test anomaly rate {fold['test_anomaly_rate']:.1%} ({fold['test_anomalies']}) " +
              "  ".join(f"{m.split(',')[0].split(' (')[0]} F1 {r['f1']:.3f} (flagged {r['flagged_share_val']:.1%}->{r['flagged_share_test']:.1%})"
                        for m, r in results.items()) + f"   [{time.time() - t0:.0f} s]", flush=True)
    summary = {}
    for m in rows[0]["models"]:
        f1 = [r["models"][m]["f1"] for r in rows]
        ap = [r["models"][m]["average_precision"] for r in rows]
        summary[m] = {"f1_per_fold": f1, "f1_mean": float(np.mean(f1)), "f1_min": float(np.min(f1)), "f1_max": float(np.max(f1)),
                      "average_precision_per_fold": ap, "average_precision_mean": float(np.mean(ap))}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "rolling.json").write_text(json.dumps({"folds": rows, "summary": summary}, indent=2))
    for m, v in summary.items():
        print(f"{m:36s} F1 mean {v['f1_mean']:.3f} (min {v['f1_min']:.3f}, max {v['f1_max']:.3f})  AP mean {v['average_precision_mean']:.3f}")


if __name__ == "__main__":
    main()
