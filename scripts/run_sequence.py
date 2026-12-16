"""Train the next-event model on normal training sessions, and score it the same way as the baselines.

    python scripts/run_sequence.py
Which of the three ways to score a session is used is chosen on the validation sessions (by average precision),
and the cut-off too. The test sessions are scored once.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from aiops import evaluate, parse, sequence, sessions
from aiops.config import EVENTS, META, MODELS, RAW, REPORTS, SPLIT


def main() -> None:
    start = time.time()
    events, blocks, templates = parse.load(EVENTS, META)
    k = len(templates)
    s = sessions.build(events, blocks, k)
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    train, val, test = sessions.split_by_time(s.start, SPLIT)
    normal_train, normal_val = train[y[train] == 0], val[y[val] == 0]
    print(f"learning from {len(normal_train):,} normal training sessions; stopping on {len(normal_val):,} normal validation sessions")

    unique = len({tuple(s.sequence(i)) for i in normal_train})
    print(f"{unique:,} different event orders among the normal training sessions")

    data = {name: sequence.encode(s, idx, k) for name, idx in (("train", normal_train), ("stop", normal_val),
                                                               ("val", val), ("test", test))}
    net = sequence.fit(data["train"], data["stop"], k, log=lambda m: print(m, flush=True))
    MODELS.mkdir(exist_ok=True)
    torch.save(net.state_dict(), MODELS / "next_event_lstm.pt")

    got = {name: sequence.scores(net, *data[name]) for name in ("val", "test")}
    results = {"normal_training_sessions": int(len(normal_train)), "different_event_orders": unique, "variants": {}}
    print("variant (cut-off from validation)       precision  recall    F1   average precision   validation AP")
    for variant in got["val"]:
        val_ap = float(average_precision_score(y[val], got["val"][variant]))
        cut = evaluate.best_cut(y[val], got["val"][variant])
        r = evaluate.report(y[test], got["test"][variant], cut)
        r["validation_average_precision"] = val_ap
        r["flagged_share_val"] = float((got["val"][variant] >= cut).mean())
        r["flagged_share_test"] = float((got["test"][variant] >= cut).mean())
        results["variants"][variant] = r
        print(f"{variant:38s} {r['precision']:9.3f} {r['recall']:7.3f} {r['f1']:6.3f} {r['average_precision']:14.3f} "
              f"{val_ap:14.3f}   flagged val/test {r['flagged_share_val']:.1%} / {r['flagged_share_test']:.1%}")
    chosen = max(results["variants"], key=lambda v: results["variants"][v]["validation_average_precision"])
    results["chosen_on_validation"] = chosen
    print("chosen on validation:", chosen)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "sequence.json").write_text(json.dumps(results, indent=2))
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
