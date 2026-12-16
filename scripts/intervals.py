"""Bootstrap 95% intervals for the headline test metrics, and an alert-budget view.

    python scripts/intervals.py     # needs scripts/build_artifacts.py first
Alert budget: with the test period lasting H hours, how many alerts per hour does each model raise at its chosen
cut-off, and what precision and recall would a fixed budget of alerts per hour give?
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from aiops import evaluate, models, parse, sessions
from aiops.config import DATA, EVENTS, META, MODELS, REPORTS, SPLIT


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    s = sessions.build(events, blocks, len(templates))
    scores = pd.read_parquet(DATA / "scores.parquet")
    config = json.loads((MODELS / "detector.json").read_text())
    y = scores["label"].to_numpy()
    train, val, test = sessions.split_by_time(s.start, SPLIT)
    steady = {k: models.features(s, p, duration=False) for k, p in (("train", train), ("val", val), ("test", test))}
    forest = models.fit_isolation_forest(steady["train"])
    sources = {"keyword rule": (models.rule_score(s, val), models.rule_score(s, test), 0.5),
               "isolation forest, no duration": (models.isolation_score(forest, steady["val"]), models.isolation_score(forest, steady["test"]), None),
               "sequence model": (scores["lstm"].to_numpy()[val], scores["lstm"].to_numpy()[test], config["lstm_cut"]),
               "gradient boosting": (scores["lgbm"].to_numpy()[val], scores["lgbm"].to_numpy()[test], config["lgbm_cut"])}
    hours = float((s.start[test].max() - s.start[test].min()) / 3600)
    out = {"test_hours": hours, "models": {}}
    for name, (v, t, cut) in sources.items():
        cut = evaluate.best_cut(y[val], v) if cut is None else cut
        r = evaluate.report(y[test], t, cut)
        r["intervals_95"] = evaluate.bootstrap(y[test], t, cut)
        r["alerts_per_hour"] = r["flagged"] / hours
        budget = {}
        for per_hour in (25, 100, 250, 500):
            k = int(per_hour * hours)
            top = np.argsort(-t, kind="stable")[:k]
            hit = float(y[test][top].sum())
            budget[str(per_hour)] = {"alerts": k, "precision": hit / max(k, 1), "recall": hit / max(float(y[test].sum()), 1)}
        r["fixed_alert_budget"] = budget
        out["models"][name] = r
        iv = r["intervals_95"]
        print(f"{name:32s} F1 {r['f1']:.3f} [{iv['f1'][0]:.3f}, {iv['f1'][1]:.3f}]  precision {r['precision']:.3f} [{iv['precision'][0]:.3f}, {iv['precision'][1]:.3f}]  "
              f"recall {r['recall']:.3f} [{iv['recall'][0]:.3f}, {iv['recall'][1]:.3f}]  {r['alerts_per_hour']:.0f} alerts/hour")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "intervals.json").write_text(json.dumps(out, indent=2))
    print(f"test period: {hours:.1f} hours")
    for name, v in out["models"].items():
        print(f"{name:32s} " + "  ".join(f"{h}/h: P {b['precision']:.2f} R {b['recall']:.2f}" for h, b in v["fixed_alert_budget"].items()))


if __name__ == "__main__":
    main()
