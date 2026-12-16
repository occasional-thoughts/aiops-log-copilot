"""Turn many alerts into a few incidents, each pointing at a machine and a time window.

Alerts are sessions the detector flagged. A machine that is having trouble produces a burst: in some short window
most of the sessions that touch it are flagged. A cell is one (machine, window). The search is greedy:

1. For every cell, count the alerts still unexplained and ask how surprising that count is if alerts were spread over
   sessions at the overall rate (binomial tail).
2. Take the most surprising cell, if it clears the bar, call it an incident, and remove its alerts.
3. Repeat, so a burst on machine A does not also create an incident for every machine A happened to talk to.
4. Merge incidents on the same machine in neighbouring windows.

Alerts left over are isolated. The settings are fixed in advance, not tuned on test data. This finds where alerts
concentrate; it does not prove that machine is the cause.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

WINDOW_S = 900            # 15 minutes
MIN_ALERTS = 5
MAX_P = 1e-9


@dataclass
class Incident:
    machine: int
    first_window: int
    last_window: int
    alerts: np.ndarray            # session numbers (indices into the arrays passed in)
    log10_p: float

    @property
    def size(self) -> int:
        return len(self.alerts)


def find(session: np.ndarray, machine: np.ndarray, start: np.ndarray, alert: np.ndarray, n_machines: int,
         window_s: int = WINDOW_S, min_alerts: int = MIN_ALERTS, max_p: float = MAX_P):
    """Incidents and the isolated alerts.

    session, machine: one row per (session, machine) pair. start: start time of each session. alert: bool per session.
    Returns (incidents, isolated alert sessions).
    """
    window = ((start - start.min()) // window_s).astype(np.int64)
    n_windows = int(window.max()) + 1
    cell = machine.astype(np.int64) * n_windows + window[session]
    size = n_windows * n_machines
    sessions_in_cell = np.bincount(cell, minlength=size)
    base = float(alert.mean()) if alert.any() else 0.0
    left = alert.astype(np.float64).copy()
    picked: list[Incident] = []
    while base > 0:
        k = np.bincount(cell, weights=left[session], minlength=size)
        eligible = k >= min_alerts
        if not eligible.any():
            break
        p = np.ones(size)
        p[eligible] = binom.sf(k[eligible] - 1, sessions_in_cell[eligible], base)
        best = int(np.argmin(p))
        if p[best] > max_p:
            break
        members = np.unique(session[(cell == best)])
        members = members[left[members] > 0]
        picked.append(Incident(best // n_windows, best % n_windows, best % n_windows, members, float(np.log10(max(p[best], 1e-300)))))
        left[members] = 0
    merged: list[Incident] = []
    for inc in sorted(picked, key=lambda i: (i.machine, i.first_window)):
        if merged and merged[-1].machine == inc.machine and inc.first_window - merged[-1].last_window <= 1:
            last = merged[-1]
            merged[-1] = Incident(last.machine, last.first_window, max(last.last_window, inc.last_window),
                                  np.concatenate([last.alerts, inc.alerts]), min(last.log10_p, inc.log10_p))
        else:
            merged.append(inc)
    return merged, np.flatnonzero(left > 0)
