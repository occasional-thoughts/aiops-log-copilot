"""Is gradient boosting just relearning the labelling rules?

The HDFS labels were produced by rules over particular log messages. This removes, one at a time, the feature the
model leans on most (by gain), retrains, and rescores on the untouched test sessions. If the score stays high, the
signal is spread over many features. If it collapses, it was resting on a few rule messages.

    python scripts/ablation.py
Cut-offs come from validation. Test is scored once per round.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aiops import evaluate, models, parse, sessions
from aiops.config import EVENTS, META, RAW, REPORTS, SPLIT

ROUNDS = 14


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    s = sessions.build(events, blocks, len(templates))
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    train, val, test = sessions.split_by_time(s.start, SPLIT)
    x = {k: models.features(s, p, duration=False) for k, p in (("train", train), ("val", val), ("test", test))}
    removed: list[str] = []
    rows = []
    for step in range(ROUNDS + 1):
        keep = [c for c in x["train"].columns if c not in removed]
        booster = models.fit_lgbm(x["train"][keep], y[train], x["val"][keep], y[val])
        cut = evaluate.best_cut(y[val], booster.predict(x["val"][keep]))
        r = evaluate.report(y[test], booster.predict(x["test"][keep]), cut)
        gain = dict(zip(keep, booster.feature_importance("gain")))
        top = max(gain, key=gain.get)
        label = templates[int(top.split("_")[1])] if top.startswith("event_") else top
        rows.append({"removed_so_far": list(removed), "n_removed": len(removed), "f1": r["f1"], "precision": r["precision"],
                     "recall": r["recall"], "average_precision": r["average_precision"], "next_to_remove": top,
                     "next_to_remove_label": label, "share_of_gain": float(gain[top] / sum(gain.values()))})
        print(f"removed {len(removed):2d}: F1 {r['f1']:.3f}  recall {r['recall']:.3f}  AP {r['average_precision']:.3f}   "
              f"next: {label[:70]}  ({rows[-1]['share_of_gain']:.0%} of gain)", flush=True)
        removed.append(top)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "ablation.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
