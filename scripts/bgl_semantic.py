"""Do word features, instead of template ids alone, help on BGL?  (Motivated by LogRobust and Le and Zhang 2022.)

    python scripts/bgl_semantic.py
Same split and protocol as scripts/run_bgl.py (oldest 60% train, next 20% choose the cut-off, newest 20% scored once).
Fixed before looking at any score: the candidate is "gradient boosting + word features" (B) against the existing
gradient boosting (A), and "isolation forest + 30 SVD directions of the word table" (E) against the existing forest (D).
C and F (words only) are controls. Writes reports/bgl_semantic.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from aiops import bgl, evaluate, models, sessions
from aiops.config import DATA, REPORTS, SPLIT

BGL_LOG = DATA / "raw" / "BGL" / "BGL.log"
WINDOW = 100


def main() -> None:
    with open(BGL_LOG, errors="replace") as h:
        events, blocks, templates, y, _ = bgl.read_log(h, WINDOW)
    with open(BGL_LOG, errors="replace") as h:
        words, vocabulary = bgl.read_words(h, WINDOW)
    assert words.shape[0] == len(blocks), (words.shape, len(blocks))
    print(f"{len(blocks):,} windows, {len(templates)} templates, {len(vocabulary)} words", flush=True)
    s = sessions.build(events, blocks, len(templates))
    train, val, test = sessions.split_by_time(s.start, SPLIT)
    base = {n: models.features(s, p, duration=False) for n, p in (("train", train), ("val", val), ("test", test))}
    scaled = words.copy()
    scaled.data = np.log1p(scaled.data)
    logw = {n: scaled[p] for n, p in (("train", train), ("val", val), ("test", test))}
    sets = {}

    def gb(name, parts):
        X = {n: sparse.hstack([sparse.csr_matrix(base[n].to_numpy(dtype=np.float32)) if p == "base" else logw[n] for p in parts]).tocsr() for n in base}
        b = models.fit_lgbm(X["train"], y[train], X["val"], y[val])
        sets[name] = (b.predict(X["val"]), b.predict(X["test"]))

    gb("A gradient boosting (existing)", ["base"])
    gb("B gradient boosting + words", ["base", "words"])
    gb("C gradient boosting, words only", ["words"])
    svd = TruncatedSVD(30, random_state=0).fit(logw["train"])
    z = {n: svd.transform(logw[n]) for n in logw}

    def forest(name, use_base, use_svd):
        def tab(n):
            return np.hstack(([base[n].to_numpy()] if use_base else []) + ([z[n]] if use_svd else []))
        f = models.fit_isolation_forest(tab("train"))
        sets[name] = (models.isolation_score(f, tab("val")), models.isolation_score(f, tab("test")))

    forest("D isolation forest (existing)", True, False)
    forest("E isolation forest + word SVD", True, True)
    forest("F isolation forest, word SVD only", False, True)
    out = {"windows": len(blocks), "words": len(vocabulary), "anomaly_rate_test": float(y[test].mean())}
    for name, (v, t) in sets.items():
        cut = evaluate.best_cut(y[val], v)
        r = evaluate.report(y[test], t, cut)
        flagged = t >= cut
        r["false_alarm_rate"] = float(flagged[y[test] == 0].mean())      # 1 - specificity, the column Le and Zhang add
        r["flagged_share_test"] = float(flagged.mean())
        r["intervals_95"] = evaluate.bootstrap(y[test], t, cut, rounds=200)
        out[name] = r
        print(f"{name:36s} P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f} [{r['intervals_95']['f1'][0]:.3f}, {r['intervals_95']['f1'][1]:.3f}] AP {r['average_precision']:.3f} AUC {r['auc']:.3f} false-alarm {r['false_alarm_rate']:.3f}", flush=True)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "bgl_semantic.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
