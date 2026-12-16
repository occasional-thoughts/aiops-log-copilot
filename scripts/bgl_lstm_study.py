"""Why is the BGL next-event model so weak, and do word inputs help?  (Le and Zhang 2022; LogRobust 2019.)

    python scripts/bgl_lstm_study.py
Part 1, diagnosis (test windows, existing model): the papers say next-event models flag every message they did not see in
training, so a window containing one is flagged whether or not it is anomalous. Here: of the test windows, the share that
hold a template absent from the training windows, and the flagged share and F1 inside and outside that group.
Part 2, word inputs: the same model with each message's words added to its input. Three seeds each, the cut-off chosen on
validation as always, validation AUC and average precision compared first; test is scored for both and reported either
way. Writes reports/bgl_lstm_study.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from aiops import bgl, evaluate, sequence, sessions
from aiops.config import DATA, REPORTS, SPLIT

BGL_LOG = DATA / "raw" / "BGL" / "BGL.log"
WINDOW = 100
SEEDS = (0, 1, 2)


def main() -> None:
    with open(BGL_LOG, errors="replace") as h:
        events, blocks, templates, y, _ = bgl.read_log(h, WINDOW)
    with open(BGL_LOG, errors="replace") as h:
        _, vocabulary = bgl.read_words(h, WINDOW)
    k = len(templates)
    s = sessions.build(events, blocks, k)
    train, val, test = sessions.split_by_time(s.start, SPLIT)
    normal_train, normal_val = train[y[train] == 0], val[y[val] == 0]
    seen = s.counts[train].sum(axis=0) > 0
    unseen_in = (s.counts[:, ~seen].sum(axis=1) > 0)
    out = {"templates": k, "templates_absent_from_train": int((~seen).sum())}
    data = {n: sequence.encode(s, p, k, WINDOW) for n, p in (("train", normal_train), ("val", normal_val), ("val_all", val), ("test", test))}
    words = torch.from_numpy(bgl.template_words(templates, vocabulary))
    results = {}
    for label, w in (("ids only (existing)", None), ("ids + words", words)):
        runs = []
        for seed in SEEDS:
            net = sequence.fit(data["train"], data["val"], k, log=lambda m: None, words=w, seed=seed)
            sc = {n: sequence.scores(net, *data[n])["biggest surprise"] for n in ("val_all", "test")}
            cut = evaluate.best_cut(y[val], sc["val_all"])
            r = evaluate.report(y[test], sc["test"], cut)
            flagged = sc["test"] >= cut
            runs.append({"seed": seed, "val_auc": float(roc_auc_score(y[val], sc["val_all"])), "val_ap": float(average_precision_score(y[val], sc["val_all"])),
                         "test_f1": r["f1"], "test_precision": r["precision"], "test_recall": r["recall"], "test_auc": r["auc"], "test_ap": r["average_precision"],
                         "flagged_share_test": float(flagged.mean()), "flagged": flagged, "scores": sc["test"]})
            print(f"{label:22s} seed {seed}: val AUC {runs[-1]['val_auc']:.3f} AP {runs[-1]['val_ap']:.3f} | test F1 {r['f1']:.3f} P {r['precision']:.3f} R {r['recall']:.3f} AUC {r['auc']:.3f} flagged {flagged.mean():.1%}", flush=True)
        results[label] = runs
    # Part 1 uses the existing model's first seed
    flagged = results["ids only (existing)"][0]["flagged"]
    group = unseen_in[test]
    diag = {"test_windows": int(len(test)), "share_with_a_template_absent_from_train": float(group.mean())}
    for name, mask in (("with an absent template", group), ("without", ~group)):
        if mask.sum():
            f = flagged[mask]
            diag[name] = {"windows": int(mask.sum()), "flagged_share": float(f.mean()), "anomaly_rate": float(y[test][mask].mean()),
                          "f1": evaluate.precision_recall_f1(y[test][mask], f.astype(int))["f1"]}
    out["diagnosis"] = diag
    print(json.dumps(diag, indent=2))
    out["runs"] = {label: [{k2: v for k2, v in r.items() if k2 not in ("flagged", "scores")} for r in runs] for label, runs in results.items()}
    out["mean"] = {label: {m: float(np.mean([r[m] for r in runs])) for m in ("val_auc", "val_ap", "test_f1", "test_auc", "test_ap", "flagged_share_test")} for label, runs in results.items()}
    for label, m in out["mean"].items():
        print(label, {a: round(b, 3) for a, b in m.items()})
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "bgl_lstm_study.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
