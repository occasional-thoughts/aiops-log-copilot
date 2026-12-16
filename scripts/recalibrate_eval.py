"""Does an hourly self-adjusting cut-off fix the drift failures, without hurting the folds that were fine?

    python scripts/recalibrate_eval.py       # retrains each fold's models once (about 20 minutes), then caches scores
Same four rolling folds as scripts/rolling.py. For each unsupervised model the fixed cut-off (chosen on validation,
as before) is compared with the self-adjusting cut-off of aiops.recalibrate. Everything about the rule was fixed before
looking at test results: share = share flagged on validation, can only raise the cut. Three designs, in the order tried: hourly bins (too slow for a one-hour shift), 10-minute bins (reacts, but also
suppresses real bursts in healthy folds), and the same with a gate that applies the raised cut only when the trailing alert
rate is over 3 times the validation rate (the main design). Each later design was made after seeing the earlier one fail
on these same folds, and there is only one real drift event in the log, so treat the result as a demonstration. Two other
gated settings are sensitivity checks. Gradient boosting is included as a control.
Writes reports/recalibrate.json. With --heldout it scores only the 60-minute gated design on three new origins
(0.20, 0.52, 0.68) and writes reports/recalibrate_heldout.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aiops import evaluate, models, parse, recalibrate, sequence, sessions
from aiops.config import DATA, EVENTS, META, RAW, REPORTS

ORIGINS = (0.30, 0.45, 0.60, 0.75)
WINDOW = 0.10
CACHE = DATA / "rolling_scores.npz"
# (name, bin seconds, trailing seconds). The first design was hourly; it was too slow to react and is kept for the record.
# The 10 minute / 30 minute design was fixed after seeing that failure, and the other two are sensitivity checks.
MODES = (("hourly_2h (first design)", 3600, 7200, None), ("bins_10min_trail_30min (second design)", 600, 1800, None),
         ("gated_10min_trail_30min (main)", 600, 1800, 3.0), ("gated_5min_trail_15min", 300, 900, 3.0),
         ("gated_10min_trail_60min", 600, 3600, 3.0))


def fold_scores(s, y, k, order, origin):
    n = len(order)
    a, b, c = int(origin * n), int((origin + WINDOW) * n), int((origin + 2 * WINDOW) * n)
    train, val, test = order[:a], order[a:b], order[b:c]
    x = {name: models.features(s, part, duration=False) for name, part in (("train", train), ("val", val), ("test", test))}
    out = {}
    forest = models.fit_isolation_forest(x["train"])
    out["isolation forest"] = (models.isolation_score(forest, x["val"]), models.isolation_score(forest, x["test"]))
    booster = models.fit_lgbm(x["train"], y[train], x["val"], y[val])
    out["gradient boosting"] = (booster.predict(x["val"]), booster.predict(x["test"]))
    net = sequence.fit(sequence.encode(s, train[y[train] == 0], k), sequence.encode(s, val[y[val] == 0], k), k, log=lambda m: None)
    got = {name: sequence.scores(net, *sequence.encode(s, part, k))["biggest surprise"] for name, part in (("val", val), ("test", test))}
    out["sequence model"] = (got["val"], got["test"])
    return train, val, test, out


def main() -> None:
    global ORIGINS, MODES
    heldout = "--heldout" in sys.argv
    if heldout:
        # Frozen before scoring: the one design that looked best on the four original folds, on origins nobody tuned on.
        ORIGINS = (0.20, 0.52, 0.68)
        MODES = tuple(m for m in MODES if m[0] == "gated_10min_trail_60min")
    events, blocks, templates = parse.load(EVENTS, META)
    k = len(templates)
    s = sessions.build(events, blocks, k)
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    order = np.argsort(s.start, kind="stable")
    cache = dict(np.load(CACHE)) if CACHE.exists() else {}
    folds = []
    for origin in ORIGINS:
        n = len(order)
        a, b, c = int(origin * n), int((origin + WINDOW) * n), int((origin + 2 * WINDOW) * n)
        train, val, test = order[:a], order[a:b], order[b:c]
        names = ["isolation forest", "gradient boosting", "sequence model"]
        if not all(f"{origin}|{m}|{p}" in cache for m in names for p in ("val", "test")):
            print(f"origin {origin}: training ...", flush=True)
            _, _, _, got = fold_scores(s, y, k, order, origin)
            for m, (v, t) in got.items():
                cache[f"{origin}|{m}|val"], cache[f"{origin}|{m}|test"] = v, t
            np.savez(CACHE, **cache)
        row = {"origin": origin, "test_anomaly_rate": float(y[test].mean()), "models": {}}
        for m in names:
            v, t = cache[f"{origin}|{m}|val"], cache[f"{origin}|{m}|test"]
            cut = evaluate.best_cut(y[val], v)
            share = float((v >= cut).mean())
            score = np.zeros(len(s)); score[val], score[test] = v, t
            res = {"fixed": {**evaluate.precision_recall_f1(y[test], t >= cut), "flagged_share": float((t >= cut).mean())},
                   "average_precision": float(evaluate.report(y[test], t, cut)["average_precision"]), "validation_flag_share": share}
            for label, bin_s, trail_s, gate in MODES:
                cuts = recalibrate.adaptive_cuts(score, s.start, s.end, np.concatenate([val, test]), test, cut, share, bin_s, trail_s, gate)
                flagged = t >= cuts
                res[label] = {**evaluate.precision_recall_f1(y[test], flagged), "flagged_share": float(flagged.mean())}
            row["models"][m] = res
        folds.append(row)
        shown = MODES[0][0] if heldout else "gated_10min_trail_30min (main)"
        print(f"origin {origin}: " + "  ".join(f"{m.split()[0]} fixed F1 {r['fixed']['f1']:.3f} ({r['fixed']['flagged_share']:.1%}) -> adaptive F1 {r[shown]['f1']:.3f} ({r[shown]['flagged_share']:.1%})"
                                                for m, r in row["models"].items()), flush=True)
    summary = {}
    for m in folds[0]["models"]:
        for mode in ("fixed", *[m[0] for m in MODES]):
            f1 = [f["models"][m][mode]["f1"] for f in folds]
            summary[f"{m} | {mode}"] = {"f1_per_fold": f1, "f1_mean": float(np.mean(f1)), "f1_min": float(np.min(f1))}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / ("recalibrate_heldout.json" if heldout else "recalibrate.json")).write_text(json.dumps({"folds": folds, "summary": summary}, indent=2))
    for name, v in summary.items():
        print(f"{name:42s} F1 per fold {[round(x, 3) for x in v['f1_per_fold']]}  mean {v['f1_mean']:.3f}  min {v['f1_min']:.3f}")


if __name__ == "__main__":
    main()
