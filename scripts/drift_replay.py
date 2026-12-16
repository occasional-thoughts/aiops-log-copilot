"""Replay the log hour by hour through the drift monitor, and check it against what really went wrong.

    python scripts/drift_replay.py
The reference is the oldest 45% of sessions, the same training period as rolling fold 2, where the isolation forest
went from flagging 1.5% of validation sessions to 62.5% of test sessions. The question: does the monitor raise its
trigger in the hour when that model's alert rate blows up, and does it stay quiet before then?
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aiops import drift, evaluate, models, parse, sessions
from aiops.config import EVENTS, META, RAW, REPORTS


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    s = sessions.build(events, blocks, len(templates))
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    order = np.argsort(s.start, kind="stable")
    n = len(order)
    train, val = order[: int(0.45 * n)], order[int(0.45 * n): int(0.55 * n)]
    forest = models.fit_isolation_forest(models.features(s, train, duration=False))
    cut = evaluate.best_cut(y[val], models.isolation_score(forest, models.features(s, val, duration=False)))
    base_share = float((models.isolation_score(forest, models.features(s, val, duration=False)) >= cut).mean())
    monitor = drift.Monitor(base_share)
    hour = ((s.start - s.start.min()) // 3600).astype(int)
    first_after = int(hour[order[int(0.45 * n)]])
    rows = []
    for h in range(int(hour.max()) + 1):
        idx = np.flatnonzero(hour == h)
        share = None
        if h >= first_after and len(idx) >= monitor.min_sessions:
            share = float((models.isolation_score(forest, models.features(s, idx, duration=False)) >= cut).mean())
        row = monitor.update(s.counts[idx], share, f"hour {h}")
        if not row.get("skipped"):
            row["anomaly_rate"] = float(y[idx].mean())
            row["after_training_period"] = h >= first_after
        rows.append(row)
    scored = [r for r in rows if not r.get("skipped") and r["after_training_period"]]
    for r in scored:
        print(f"{r['window']:8s} sessions {r['sessions']:6d}  PSI vs previous hour {r['psi_vs_previous'] if r['psi_vs_previous'] is None else round(r['psi_vs_previous'], 2)}  "
              f"forest flags {r['alert_share']:6.1%}  {'TRIGGER' if r['trigger'] else ''}")
    misfiring = [r["window"] for r in scored if r["alert_share"] > 3 * max(base_share, 0.01)]
    triggered = [r["window"] for r in scored if r["trigger"]]
    mix_hours = [r["window"] for r in scored if r["mix_changed"]]
    before = [r for r in rows if not r.get("skipped") and not r["after_training_period"] and r["psi_vs_previous"] is not None]
    out = {"reference_sessions": int(len(train)), "validation_flagged_share": base_share, "hours_forest_misfires": misfiring,
           "hours_triggered": triggered, "hours_mix_changed": mix_hours,
           "misfiring_hours_missed": [h for h in misfiring if h not in triggered],
           "triggers_in_hours_the_forest_was_fine": [h for h in triggered if h not in misfiring],
           "psi_changes_in_the_training_period": int(sum(r["mix_changed"] for r in before)), "windows_in_training_period": len(before),
           "hours": rows}
    print(f"\nforest misfires in: {misfiring}\nmonitor triggers in: {triggered}\nmisfires missed: {out['misfiring_hours_missed']}; "
          f"triggers in fine hours: {out['triggers_in_hours_the_forest_was_fine']}")
    print(f"mix changes within the training period itself: {out['psi_changes_in_the_training_period']} of {len(before)} windows (it was a busy, changing period)")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "drift_replay.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
