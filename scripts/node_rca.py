"""Do anomalies pile up on particular machines?

For each machine: the share of its sessions that are anomalous, divided by the overall share (lift). Whether a lift
is more than chance is judged against a permutation null: labels are shuffled within ten time slices (so drift in
the anomaly rate cannot create a pattern) and the largest lift over all machines is recorded each time. A machine
is called notable only if its lift beats the 95th percentile of that largest-lift distribution, which accounts for
looking at 200 machines at once.

Then two checks that matter more than the p-value: do machines that were bad in the oldest 60% of the log stay
bad in the newest 20%, and do they stay bad if the sessions are scored by the model instead of the labels?

    python scripts/node_rca.py      # needs scripts/scan_nodes.py and scripts/build_artifacts.py first
There is no ground truth for which machines were faulty, so this reports concentration, not proven causes.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr

from aiops.config import DATA, MODELS, REPORTS

MIN_SESSIONS = 300
PERMUTATIONS = 1000


def incidence(pairs: pd.DataFrame, n_sessions: int, n_machines: int):
    return sparse.csr_matrix((np.ones(len(pairs), dtype=np.float32), (pairs["session"], pairs["machine"])),
                             shape=(n_sessions, n_machines))


def rates(S, y: np.ndarray, rows: np.ndarray):
    sub = S[rows]
    touched = np.asarray(sub.sum(axis=0)).ravel()
    bad = np.asarray(sub.T @ y[rows].astype(np.float32)).ravel()
    return touched, bad


def main() -> None:
    scores = pd.read_parquet(DATA / "scores.parquet")
    machines = json.loads((DATA / "machines.json").read_text())
    pairs = pd.read_parquet(DATA / "nodes.parquet")
    config = json.loads((MODELS / "detector.json").read_text())
    S = incidence(pairs, len(scores), len(machines))
    y = scores["label"].to_numpy()
    everything = np.arange(len(scores))
    touched, bad = rates(S, y, everything)
    base = y.mean()
    enough = touched >= MIN_SESSIONS
    lift = np.where(enough, (bad / np.maximum(touched, 1)) / base, 0.0)

    # Permutation null: shuffle labels within ten equal slices of the session order (the sessions are in time order of first appearance).
    rng = np.random.default_rng(0)
    slices = np.array_split(everything, 10)
    max_lift = np.zeros(PERMUTATIONS)
    for k in range(PERMUTATIONS):
        shuffled = y.copy()
        for part in slices:
            shuffled[part] = rng.permutation(y[part])
        _, b = rates(S, shuffled, everything)
        max_lift[k] = np.max(np.where(enough, (b / np.maximum(touched, 1)) / base, 0.0))
    threshold = float(np.percentile(max_lift, 95))
    order = np.argsort(-lift)[:10]
    out = {"machines": len(machines), "machines_with_enough_sessions": int(enough.sum()), "overall_anomaly_rate": float(base),
           "null_95th_percentile_of_largest_lift": threshold, "largest_lift": float(lift.max()),
           "notable_machines": int((lift > threshold).sum()),
           "top": [{"machine": machines[m], "sessions": int(touched[m]), "anomalous": int(bad[m]), "lift": float(lift[m])} for m in order]}

    # Does a machine's record persist? Oldest 60% (train) versus newest 20% (test).
    train, test = np.flatnonzero(scores["split"] == "train"), np.flatnonzero(scores["split"] == "test")
    t_train, b_train = rates(S, y, train)
    t_test, b_test = rates(S, y, test)
    both = (t_train >= MIN_SESSIONS) & (t_test >= MIN_SESSIONS // 3)
    r_train = b_train[both] / t_train[both]
    r_test = b_test[both] / t_test[both]
    rho = float(spearmanr(r_train, r_test).statistic)
    top_train = set(np.argsort(-r_train)[:10])
    top_test = set(np.argsort(-r_test)[:10])
    out["persistence"] = {"machines_compared": int(both.sum()), "spearman_train_vs_test": rho, "top10_overlap": len(top_train & top_test)}

    # Does the model's view agree with the labels' view on the test period?
    flagged = (scores["lgbm"].to_numpy() >= config["lgbm_cut"]).astype(np.float32)
    t_f, b_f = rates(S, flagged, test)
    ok = t_f >= MIN_SESSIONS // 3
    out["model_vs_labels_on_test"] = {"spearman": float(spearmanr(b_f[ok] / t_f[ok], b_test[ok] / np.maximum(t_test[ok], 1)).statistic)}
    print(json.dumps({k: v for k, v in out.items() if k != "top"}, indent=2))
    for r in out["top"][:5]:
        print(f"  {r['machine']:16s} {r['sessions']:7d} sessions  {r['anomalous']:5d} anomalous  lift {r['lift']:.2f}")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "node_rca.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
