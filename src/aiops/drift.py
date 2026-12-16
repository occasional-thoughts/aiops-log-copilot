"""Has the traffic changed enough that a trained model should not be trusted?

An unsupervised detector calls rare things anomalous. When a rare kind of session becomes common (a new workload), it
starts raising alerts on normal traffic. Two signals catch that:

1. Change in the mix of session profiles, measured with the population stability index (PSI) between a window and
   the window or windows just before it. A profile is a session's message counts (capped at 7 per message type), so a
   13-event session and a 19-event session are different profiles. PSI is a change detector: it jumps when the mix
   changes and falls back when the new mix has settled.
2. Alert rate: the share of sessions the detector flagged, compared with its share on validation data. This stays high
   for as long as the model is misfiring, which PSI does not.

The limits were set after looking at one real shift in this log (see scripts/drift_replay.py). They show the monitor
behaves sensibly on that shift, not that it will on others.
"""

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-4
CAP = 7
TOP_PROFILES = 40


def psi(reference: np.ndarray, current: np.ndarray) -> float:
    """Population stability index between two count vectors over the same categories."""
    p = np.maximum(reference / max(reference.sum(), 1), EPS)
    q = np.maximum(current / max(current.sum(), 1), EPS)
    return float(np.sum((q - p) * np.log(q / p)))


def profiles(counts: np.ndarray) -> np.ndarray:
    """One integer per session identifying its message counts (each capped at CAP)."""
    capped = np.minimum(counts, CAP).astype(np.int64)
    weights = np.random.default_rng(0).integers(1, 2**61, counts.shape[1], dtype=np.int64)
    return (capped * weights).sum(axis=1)


@dataclass
class Monitor:
    baseline_alert_share: float                  # share of validation sessions the detector flagged
    trail: int = 1                               # how many previous windows form the PSI reference
    psi_limit: float = 1.0
    alert_ratio: float = 3.0                     # alert share this many times the baseline is "too many"
    min_sessions: int = 2000
    previous: list = field(default_factory=list)
    history: list = field(default_factory=list)

    def update(self, window_counts: np.ndarray, alert_share: float | None = None, label: str = "") -> dict:
        if len(window_counts) < self.min_sessions:
            return {"window": label, "sessions": len(window_counts), "skipped": True, "trigger": False}
        now = profiles(window_counts)
        change = None
        if len(self.previous) >= self.trail:
            reference = np.concatenate(self.previous[-self.trail:])
            labels, counts = np.unique(reference, return_counts=True)
            top = labels[np.argsort(-counts)[:TOP_PROFILES]]

            def histogram(p):
                return np.array([(p == t).sum() for t in top] + [(~np.isin(p, top)).sum()], dtype=float)

            change = psi(histogram(reference), histogram(now))
        self.previous.append(now)
        changed = change is not None and change > self.psi_limit
        too_many = alert_share is not None and alert_share > self.alert_ratio * max(self.baseline_alert_share, 0.01)
        row = {"window": label, "sessions": len(window_counts), "psi_vs_previous": change, "alert_share": alert_share,
               "mix_changed": bool(changed), "too_many_alerts": bool(too_many), "trigger": bool(changed or too_many)}
        self.history.append(row)
        return row
