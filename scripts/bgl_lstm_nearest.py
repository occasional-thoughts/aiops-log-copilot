"""Map messages the model never saw in training onto the most similar message it did see, then run the same LSTM.

    python scripts/bgl_lstm_nearest.py
Motivated by scripts/bgl_lstm_study.py, which found 84% of test windows hold a template absent from training and the
LSTM flags all of them, and by LogAnomaly (Meng et al., IJCAI 2019), which matches unseen messages to known ones by meaning.
Here similarity is cosine over message words (no labels; "seen" means present in the training windows only).
Same three seeds, split and cut-off rule as bgl_lstm_study.py, whose 'ids only' result is the comparison. Decided before
running: judged on the mean over seeds of validation AUC and test F1, reported either way. Writes reports/bgl_lstm_nearest.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from aiops import bgl, evaluate, sequence, sessions
from aiops.config import DATA, REPORTS, SPLIT

BGL_LOG = DATA / "raw" / "BGL" / "BGL.log"
WINDOW, SEEDS = 100, (0, 1, 2)


def nearest_seen(templates, vocabulary, seen) -> np.ndarray:
    """remap[i] = i if template i was seen in training, else the seen template with the most similar words."""
    w = bgl.template_words(templates, vocabulary)
    unit = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
    remap = np.arange(len(templates))
    absent = np.flatnonzero(~seen)
    if len(absent):
        sim = unit[absent] @ unit[seen].T
        remap[absent] = np.flatnonzero(seen)[sim.argmax(axis=1)]
    return remap


def main() -> None:
    with open(BGL_LOG, errors="replace") as h:
        events, blocks, templates, y, _ = bgl.read_log(h, WINDOW)
    with open(BGL_LOG, errors="replace") as h:
        _, vocabulary = bgl.read_words(h, WINDOW)
    k = len(templates)
    s0 = sessions.build(events, blocks, k)
    train, val, test = sessions.split_by_time(s0.start, SPLIT)
    seen = s0.counts[train].sum(axis=0) > 0
    remap = nearest_seen(templates, vocabulary, seen)
    events = events.assign(event=remap[events["event"].to_numpy()].astype(np.int32))
    s = sessions.build(events, blocks, k)
    normal_train, normal_val = train[y[train] == 0], val[y[val] == 0]
    data = {n: sequence.encode(s, p, k, WINDOW) for n, p in (("train", normal_train), ("val", normal_val), ("val_all", val), ("test", test))}
    out = {"templates": k, "absent_from_train": int((~seen).sum()), "runs": []}
    for seed in SEEDS:
        net = sequence.fit(data["train"], data["val"], k, log=lambda m: None, seed=seed)
        sc = {n: sequence.scores(net, *data[n])["biggest surprise"] for n in ("val_all", "test")}
        cut = evaluate.best_cut(y[val], sc["val_all"])
        r = evaluate.report(y[test], sc["test"], cut)
        run = {"seed": seed, "val_auc": float(roc_auc_score(y[val], sc["val_all"])), "val_ap": float(average_precision_score(y[val], sc["val_all"])),
               "test_f1": r["f1"], "test_precision": r["precision"], "test_recall": r["recall"], "test_auc": r["auc"], "test_ap": r["average_precision"],
               "flagged_share_test": float((sc["test"] >= cut).mean())}
        out["runs"].append(run)
        print(f"nearest-seen seed {seed}: val AUC {run['val_auc']:.3f} AP {run['val_ap']:.3f} | test F1 {run['test_f1']:.3f} P {run['test_precision']:.3f} R {run['test_recall']:.3f} AUC {run['test_auc']:.3f} flagged {run['flagged_share_test']:.1%}", flush=True)
    out["mean"] = {m: float(np.mean([r[m] for r in out["runs"]])) for m in ("val_auc", "val_ap", "test_f1", "test_auc", "test_ap", "flagged_share_test")}
    print({a: round(b, 3) for a, b in out["mean"].items()})
    (REPORTS / "bgl_lstm_nearest.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
