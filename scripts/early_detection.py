"""Catch anomalies while the session is still open.

    python scripts/early_detection.py     # needs scripts/build_artifacts.py first
Part 1: a gradient boosting model trained on prefixes, used for early alerts only. The verdict when a session closes still
comes from the whole-session model (the deployed one), so early alerting cannot lower the final precision.
The early cut-off is the lowest score at which the pooled validation prefixes reach 95% precision, because an early
page is costly if wrong. A model trained only on whole sessions cannot judge a session
that has just started (its counts look unlike anything it saw), so the early model is trained on the first 4, 8, 16
and 32 events of each training session as well as on the whole sessions. A session alerts at the first checkpoint
where the score reaches the cut-off. The cut-off is chosen on validation sessions, pooled over all checkpoints.
Part 2: the first lines of the raw log are replayed through `stream.OnlineDetector` using this model. Online alerts for
sessions seen in full are compared with the offline rule applied to the same sessions.
Writes models/lgbm_early.txt, the early cut-off into models/detector.json, and reports/early_detection.json.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lightgbm as lgb
import numpy as np
import pandas as pd

from aiops import evaluate, models, parse, sessions
from aiops.config import DATA, EVENTS, META, MODELS, RAW, REPORTS, SPLIT
from aiops.stream import OnlineDetector

CHECKPOINTS = (4, 8, 16, 32)
PRECISION_TARGET = 0.95
REPLAY_LINES = 400_000


def stacked(s, idx, y):
    """Prefix rows for sessions longer than each checkpoint, plus the whole sessions."""
    lengths = s.lengths()
    frames, labels = [], []
    for length in CHECKPOINTS:
        rows = idx[lengths[idx] > length]
        frames.append(models.prefix_features(s, length, rows))
        labels.append(y[rows])
    frames.append(models.features(s, idx, duration=False))
    labels.append(y[idx])
    return pd.concat(frames, ignore_index=True), np.concatenate(labels)


def first_flag(s, idx, booster, cut, final_booster, final_cut):
    """For each session: the checkpoint (as an event count) at which it first alerts, or 0 if never (whole session scored last)."""
    lengths = s.lengths()
    first = np.zeros(len(idx), dtype=int)
    for length in (*CHECKPOINTS,):
        due = (lengths[idx] > length) & (first == 0)
        if due.any():
            score = booster.predict(models.prefix_features(s, length, idx[due]))
            first[np.flatnonzero(due)[score >= cut]] = length
    rest = first == 0
    if rest.any():
        score = final_booster.predict(models.features(s, idx[rest], duration=False))
        hit = score >= final_cut
        # a session that never alerted at a checkpoint is judged when it closes: its length stands in for "closed"
        first[np.flatnonzero(rest)[hit]] = -1
    return first


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    k = len(templates)
    s = sessions.build(events, blocks, k)
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    train, val, test = sessions.split_by_time(s.start, SPLIT)
    x_train, y_train = stacked(s, train, y)
    x_val, y_val = stacked(s, val, y)
    booster = models.fit_lgbm(x_train, y_train, x_val, y_val)
    from sklearn.metrics import precision_recall_curve
    prefix_rows = np.arange(len(x_val)) < len(x_val) - len(val)          # the last len(val) rows are whole sessions
    precision, recall, cuts = precision_recall_curve(y_val[prefix_rows], booster.predict(x_val[prefix_rows]))
    reach = precision[:-1] >= PRECISION_TARGET
    cut = float(cuts[np.argmax(reach)] if reach.any() else cuts[np.argmax(precision[:-1])])
    final_booster = lgb.Booster(model_file=str(MODELS / "lgbm.txt"))
    final_cut = json.loads((MODELS / "detector.json").read_text())["lgbm_cut"]
    booster.save_model(str(MODELS / "lgbm_early.txt"))
    config = json.loads((MODELS / "detector.json").read_text())
    config |= {"early_cut": cut, "early_checkpoints": list(CHECKPOINTS)}
    (MODELS / "detector.json").write_text(json.dumps(config, indent=2))
    print(f"early model: {len(x_train):,} training rows, early cut-off {cut:.4f} (validation precision target {PRECISION_TARGET:.0%})")

    first = first_flag(s, test, booster, cut, final_booster, final_cut)
    truth = y[test] == 1
    flagged = first != 0
    result = evaluate.precision_recall_f1(truth.astype(int), flagged.astype(int))
    out = {"cut": cut, "checkpoints": list(CHECKPOINTS), "session_level_test": result,
           "test_sessions": int(len(test)), "test_anomalies": int(truth.sum())}
    print(f"any-time alerting on test: precision {result['precision']:.3f} recall {result['recall']:.3f} F1 {result['f1']:.3f}")
    rows = []
    lengths = s.lengths()[test]
    for length in CHECKPOINTS:
        caught = (first == length) & truth
        false = (first == length) & ~truth
        cumulative = (first > 0) & (first <= length)
        rows.append({"checkpoint_events": length, "new_anomalies_caught": int(caught.sum()),
                     "new_false_alarms": int(false.sum()), "cumulative_recall": float((cumulative & truth).sum() / truth.sum()),
                     "cumulative_precision": float((cumulative & truth).sum() / max(cumulative.sum(), 1))})
        r = rows[-1]
        print(f"by {length:2d} events: recall {r['cumulative_recall']:.3f}, precision {r['cumulative_precision']:.3f} "
              f"({r['new_anomalies_caught']} caught, {r['new_false_alarms']} false alarms at this checkpoint)")
    at_close = (first == -1)
    rows.append({"checkpoint_events": "at close", "new_anomalies_caught": int((at_close & truth).sum()),
                 "new_false_alarms": int((at_close & ~truth).sum())})
    out["by_checkpoint"] = rows

    # Lead time: how long before the session's last event the alert could have fired, for anomalies caught at a checkpoint.
    early = truth & (first > 0)
    lead = []
    for j in np.flatnonzero(early):
        i = test[j]
        lo = s.bounds[i]
        lead.append(s.end[i] - s.times[lo + first[j] - 1])
    out["lead_time_seconds"] = {"anomalies_caught_before_the_session_ended": int(early.sum()),
                                "median": float(np.median(lead)) if lead else None, "p90": float(np.percentile(lead, 90)) if lead else None}
    print(f"lead time of early alerts (seconds before the session's last event): {out['lead_time_seconds']}")
    print(f"anomalies only catchable at close: {int((at_close & truth).sum())}; never flagged: {int((truth & ~flagged).sum())}")

    # Part 2: replay the raw log.
    online = OnlineDetector(booster, templates, cut=cut, final_booster=final_booster, final_cut=final_cut, checkpoints=CHECKPOINTS)
    alerts = []
    began = time.time()
    with open(RAW / "HDFS.log", errors="replace") as handle:
        for n, text in enumerate(handle):
            if n >= REPLAY_LINES:
                break
            alerts += online.feed(text)
    seconds = time.time() - began
    flagged_online = {a.block for a in alerts if a.reason == "score"}
    novel = [a for a in alerts if a.reason == "novel message"]
    horizon = online.now - online.idle_s * 2
    complete = np.flatnonzero((s.end < horizon) & (s.lengths() > 0))
    offline_first = first_flag(s, complete, booster, cut, final_booster, final_cut)
    offline = offline_first != 0
    online_flag = np.array([blocks[i] in flagged_online for i in complete])
    agree = float((offline == online_flag).mean())
    out["replay"] = {"lines": REPLAY_LINES, "seconds": seconds, "lines_per_second": REPLAY_LINES / seconds, "alerts": len(alerts),
                     "novel_message_alerts": len(novel), "comparable_sessions": int(len(complete)), "agreement_with_offline": agree,
                     "offline_flagged_not_online": int((offline & ~online_flag).sum()), "online_flagged_not_offline": int((~offline & online_flag).sum())}
    print(f"replay: {REPLAY_LINES:,} lines in {seconds:.0f} s ({REPLAY_LINES / seconds:,.0f}/s), {len(alerts)} alerts, {len(novel)} novel-message; "
          f"{len(complete):,} fully seen sessions, agreement with the offline rule {agree:.4f}")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "early_detection.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
