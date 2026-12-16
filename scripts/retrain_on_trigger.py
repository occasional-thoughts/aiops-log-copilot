"""Does retraining when the drift monitor triggers repair the unsupervised models?

    python scripts/retrain_on_trigger.py
The monitor first triggers at hour 31 (scripts/drift_replay.py). Two ways to handle the rest of the log:
  stale:    keep the models trained on the oldest 45% of sessions, cut-offs from the 45-55% window (rolling fold 2).
  retrain:  at the trigger, retrain on every session that started before hour 33 (two hours of the new workload),
            choose cut-offs on hours 33-34, and score hours 35 to 38.
Both are scored on the same hours (35 to 38) and, for the stale models, with the same cut-offs as in fold 2.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aiops import evaluate, models, parse, sequence, sessions
from aiops.config import EVENTS, META, RAW, REPORTS

TRIGGER_HOUR, TRAIN_UNTIL, VAL_HOURS, TEST_FROM = 31, 33, (33, 35), 35


def lstm_scores(s, k, train, val_stop, parts):
    net = sequence.fit(sequence.encode(s, train, k), sequence.encode(s, val_stop, k), k, log=lambda m: None)
    return {name: sequence.scores(net, *sequence.encode(s, idx, k))["biggest surprise"] for name, idx in parts.items()}


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    k = len(templates)
    s = sessions.build(events, blocks, k)
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    hour = ((s.start - s.start.min()) // 3600).astype(int)
    order = np.argsort(s.start, kind="stable")
    n = len(order)
    test = np.flatnonzero(hour >= TEST_FROM)
    results = {"test_hours": [TEST_FROM, int(hour.max())], "test_sessions": int(len(test)), "test_anomaly_rate": float(y[test].mean()), "plans": {}}

    def forest_scores(train, val, name):
        f = models.fit_isolation_forest(models.features(s, train, duration=False))
        return {"val": models.isolation_score(f, models.features(s, val, duration=False)),
                "test": models.isolation_score(f, models.features(s, test, duration=False))}

    plans = {"stale": (order[: int(0.45 * n)], order[int(0.45 * n): int(0.55 * n)]),
             "retrain": (np.flatnonzero(hour < TRAIN_UNTIL), np.flatnonzero((hour >= VAL_HOURS[0]) & (hour < VAL_HOURS[1])))}
    for plan, (train, val) in plans.items():
        out = {"train_sessions": int(len(train)), "validation_sessions": int(len(val))}
        sc = forest_scores(train, val, plan)
        cut = evaluate.best_cut(y[val], sc["val"])
        r = evaluate.report(y[test], sc["test"], cut)
        r["flagged_share_val"], r["flagged_share_test"] = float((sc["val"] >= cut).mean()), float((sc["test"] >= cut).mean())
        out["isolation forest, no duration"] = r
        normal_train, normal_val = train[y[train] == 0], val[y[val] == 0]
        got = lstm_scores(s, k, normal_train, normal_val, {"val": val, "test": test})
        cut = evaluate.best_cut(y[val], got["val"])
        r = evaluate.report(y[test], got["test"], cut)
        r["flagged_share_val"], r["flagged_share_test"] = float((got["val"] >= cut).mean()), float((got["test"] >= cut).mean())
        out["sequence model (biggest surprise)"] = r
        results["plans"][plan] = out
        for m in ("isolation forest, no duration", "sequence model (biggest surprise)"):
            r = out[m]
            print(f"{plan:8s} {m:34s} F1 {r['f1']:.3f} precision {r['precision']:.3f} recall {r['recall']:.3f} AP {r['average_precision']:.3f}  "
                  f"flagged val {r['flagged_share_val']:.1%} -> test {r['flagged_share_test']:.1%}", flush=True)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "retrain_on_trigger.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
