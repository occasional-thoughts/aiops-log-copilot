"""How much does the headline HDFS LSTM result move with the training seed?

    python scripts/hdfs_seed_check.py
The README reports one training run (seed 42). The BGL study (scripts/bgl_lstm_study.py) found test F1 from 0.17 to 0.38
across three seeds of the same model, so the same question is asked here on HDFS: same split, biggest-surprise score, cut-off
chosen on validation, test scored once per seed. Seeds 0, 1, 2 (the reported run used 42). Writes reports/hdfs_seed_check.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from aiops import evaluate, parse, sequence, sessions
from aiops.config import EVENTS, META, RAW, REPORTS, SPLIT


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    k = len(templates)
    s = sessions.build(events, blocks, k)
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    train, val, test = sessions.split_by_time(s.start, SPLIT)
    normal_train, normal_val = train[y[train] == 0], val[y[val] == 0]
    data = {n: sequence.encode(s, p, k) for n, p in (("train", normal_train), ("stop", normal_val), ("val", val), ("test", test))}
    runs = []
    for seed in (0, 1, 2):
        net = sequence.fit(data["train"], data["stop"], k, log=lambda m: None, seed=seed)
        sc = {n: sequence.scores(net, *data[n])["biggest surprise"] for n in ("val", "test")}
        cut = evaluate.best_cut(y[val], sc["val"])
        r = evaluate.report(y[test], sc["test"], cut)
        runs.append({"seed": seed, "val_auc": float(roc_auc_score(y[val], sc["val"])), "val_ap": float(average_precision_score(y[val], sc["val"])),
                     "test_f1": r["f1"], "test_precision": r["precision"], "test_recall": r["recall"], "test_auc": r["auc"],
                     "flagged_share_test": float((sc["test"] >= cut).mean())})
        print(runs[-1], flush=True)
    summary = {m: {"mean": float(np.mean([r[m] for r in runs])), "min": float(np.min([r[m] for r in runs])), "max": float(np.max([r[m] for r in runs]))}
               for m in ("test_f1", "test_auc", "val_ap")}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "hdfs_seed_check.json").write_text(json.dumps({"runs": runs, "summary": summary}, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
