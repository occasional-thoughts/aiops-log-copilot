"""Does training the isolation forest only on recent data make it robust to a change in what is normal?

    python scripts/forest_window.py
For each of seven rolling origins (the four of scripts/rolling.py plus 0.20, 0.52, 0.68) the forest is trained either on
all history before the validation window (the existing choice) or on only the last W hours before it. W = 12 hours was fixed
before scoring; 6 hours is a sensitivity check. Cut-offs come from the validation window as before. Writes
reports/forest_window.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aiops import evaluate, models, parse, sessions
from aiops.config import EVENTS, META, RAW, REPORTS

ORIGINS = (0.20, 0.30, 0.45, 0.52, 0.60, 0.68, 0.75)
WINDOW = 0.10
HOURS = (None, 12, 6)


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    s = sessions.build(events, blocks, len(templates))
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    order = np.argsort(s.start, kind="stable")
    n = len(order)
    rows = []
    for origin in ORIGINS:
        a, b, c = int(origin * n), int((origin + WINDOW) * n), int((origin + 2 * WINDOW) * n)
        train_all, val, test = order[:a], order[a:b], order[b:c]
        row = {"origin": origin, "test_anomaly_rate": float(y[test].mean())}
        for hours in HOURS:
            train = train_all if hours is None else train_all[s.start[train_all] >= s.start[val].min() - hours * 3600]
            forest = models.fit_isolation_forest(models.features(s, train, duration=False))
            v = models.isolation_score(forest, models.features(s, val, duration=False))
            t = models.isolation_score(forest, models.features(s, test, duration=False))
            cut = evaluate.best_cut(y[val], v)
            r = evaluate.report(y[test], t, cut)
            row["all history" if hours is None else f"last {hours} h"] = {"f1": r["f1"], "precision": r["precision"], "recall": r["recall"],
                "average_precision": r["average_precision"], "flagged_share_test": float((t >= cut).mean()), "train_sessions": int(len(train))}
        rows.append(row)
        print(f"origin {origin:.2f} " + "  ".join(f"{k}: F1 {row[k]['f1']:.3f} flagged {row[k]['flagged_share_test']:.1%} (n={row[k]['train_sessions']})"
                                                for k in ("all history", "last 12 h", "last 6 h")), flush=True)
    summary = {k: {"f1_per_origin": [r[k]["f1"] for r in rows], "f1_mean": float(np.mean([r[k]["f1"] for r in rows])), "f1_min": float(np.min([r[k]["f1"] for r in rows]))}
               for k in ("all history", "last 12 h", "last 6 h")}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "forest_window.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=2))
    for k, v in summary.items():
        print(f"{k:12s} F1 mean {v['f1_mean']:.3f}  min {v['f1_min']:.3f}  per origin {[round(x, 3) for x in v['f1_per_origin']]}")


if __name__ == "__main__":
    main()
