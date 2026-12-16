"""Score the keyword rule, the isolation forest and gradient boosting, split by time.

    python scripts/run_baselines.py
Every cut-off is chosen on the validation sessions; the test sessions are scored once.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aiops import evaluate, models, parse, sessions
from aiops.config import EVENTS, META, RAW, REPORTS, SPLIT


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    s = sessions.build(events, blocks, len(templates))
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    train, val, test = sessions.split_by_time(s.start, SPLIT)
    print(f"{len(s):,} sessions, {int(y.sum()):,} anomalous ({y.mean():.1%}); "
          f"train {len(train):,} / validation {len(val):,} / test {len(test):,}")
    print("anomalies per part:", [int(y[p].sum()) for p in (train, val, test)])

    x = {name: models.features(s, part) for name, part in (("train", train), ("val", val), ("test", test))}
    scores = {"keyword rule": {name: models.rule_score(s, part) for name, part in (("val", val), ("test", test))}}

    forest = models.fit_isolation_forest(x["train"])
    scores["isolation forest"] = {k: models.isolation_score(forest, x[k]) for k in ("val", "test")}

    # Same model without the duration feature, which shrinks over time because the log ends (see models.features).
    steady = {name: models.features(s, part, duration=False) for name, part in (("train", train), ("val", val), ("test", test))}
    forest_steady = models.fit_isolation_forest(steady["train"])
    scores["isolation forest, no duration"] = {k: models.isolation_score(forest_steady, steady[k]) for k in ("val", "test")}

    booster = models.fit_lgbm(x["train"], y[train], x["val"], y[val])
    scores["gradient boosting"] = {k: booster.predict(x[k]) for k in ("val", "test")}

    results = {"sessions": len(s), "anomaly_rate": float(y.mean()), "templates": len(templates)}
    for name, by_part in scores.items():
        cut = evaluate.best_cut(y[val], by_part["val"]) if name != "keyword rule" else 0.5
        results[name] = evaluate.report(y[test], by_part["test"], cut)
        r = results[name]
        # If the share flagged jumps between validation and test, the cut-off did not carry over (drift).
        r["flagged_share_val"] = float((by_part["val"] >= cut).mean())
        r["flagged_share_test"] = float((by_part["test"] >= cut).mean())
        print(f"{name:30s} precision {r['precision']:.3f}  recall {r['recall']:.3f}  F1 {r['f1']:.3f}  "
              f"average precision {r['average_precision']:.3f}  flagged val/test "
              f"{r['flagged_share_val']:.1%} / {r['flagged_share_test']:.1%}")
    results["anomaly_rate_by_part"] = {k: float(y[p].mean()) for k, p in (("train", train), ("val", val), ("test", test))}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "baselines.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
