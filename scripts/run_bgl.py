"""Run the same models on the BGL supercomputer log.

    python scripts/run_bgl.py [--window 100]
Needs data/raw/BGL/BGL.log (LogHub BGL, not downloaded yet). Same protocol as HDFS: split by time (oldest 60% train,
next 20% choose cut-offs, newest 20% scored once), no duration feature, sequence model scored by its biggest surprise
(chosen on HDFS, not re-chosen here). The sequence model reads the whole window (before 16 Dec 2026 it read only the
first 60 events of 100: see reports/bgl_before_fix.json and reports/bgl_windows.json). Reports intervals as well. Writes reports/bgl.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aiops import bgl, evaluate, models, sequence, sessions
from aiops.config import DATA, REPORTS, SPLIT

BGL_LOG = DATA / "raw" / "BGL" / "BGL.log"


def run(events, blocks, templates, labels, epochs: int = 12, window: int = 100) -> dict:
    k = len(templates)
    s = sessions.build(events, blocks, k)
    train, val, test = sessions.split_by_time(s.start, SPLIT)
    y = labels
    out = {"windows": len(s), "anomaly_rate": float(y.mean()), "templates": k,
           "anomaly_rate_by_part": {n: float(y[p].mean()) for n, p in (("train", train), ("val", val), ("test", test))}}
    x = {n: models.features(s, p, duration=False) for n, p in (("train", train), ("val", val), ("test", test))}
    scores = {"keyword rule": (models.rule_score(s, val), models.rule_score(s, test), 0.5)}
    forest = models.fit_isolation_forest(x["train"])
    scores["isolation forest, no duration"] = (models.isolation_score(forest, x["val"]), models.isolation_score(forest, x["test"]), None)
    if y[train].sum() and y[val].sum():
        booster = models.fit_lgbm(x["train"], y[train], x["val"], y[val])
        scores["gradient boosting"] = (booster.predict(x["val"]), booster.predict(x["test"]), None)
    normal_train, normal_val = train[y[train] == 0], val[y[val] == 0]
    if len(normal_train) and len(normal_val):
        net = sequence.fit(sequence.encode(s, normal_train, k, window), sequence.encode(s, normal_val, k, window), k, epochs=epochs, log=lambda m: None)
        got = {n: sequence.scores(net, *sequence.encode(s, p, k, window))["biggest surprise"] for n, p in (("val", val), ("test", test))}
        scores["sequence model (biggest surprise)"] = (got["val"], got["test"], None)
    for name, (v, t, cut) in scores.items():
        cut = evaluate.best_cut(y[val], v) if cut is None else cut
        r = evaluate.report(y[test], t, cut)
        r["flagged_share_val"], r["flagged_share_test"] = float((v >= cut).mean()), float((t >= cut).mean())
        if y[test].sum():
            r["intervals_95"] = evaluate.bootstrap(y[test], t, cut, rounds=200)
        out[name] = r
    return out


def main() -> None:
    window = int(sys.argv[sys.argv.index("--window") + 1]) if "--window" in sys.argv else 100
    if not BGL_LOG.exists():
        sys.exit(f"{BGL_LOG} not found: the BGL log has not been downloaded")
    with open(BGL_LOG, errors="replace") as handle:
        events, blocks, templates, labels, skipped = bgl.read_log(handle, window)
    print(f"{len(blocks):,} windows of {window} lines, {int(labels.sum()):,} anomalous ({labels.mean():.1%}), {len(templates)} templates, {skipped} unreadable lines")
    out = run(events, blocks, templates, labels, window=window)
    out["window_lines"] = window
    for name, r in out.items():
        if isinstance(r, dict) and "f1" in r:
            print(f"{name:36s} precision {r['precision']:.3f} recall {r['recall']:.3f} F1 {r['f1']:.3f} AP {r['average_precision']:.3f}  flagged val/test {r['flagged_share_val']:.1%} / {r['flagged_share_test']:.1%}")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "bgl.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
