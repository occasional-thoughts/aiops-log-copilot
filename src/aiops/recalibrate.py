"""A cut-off that follows the score distribution when "normal" changes.

Under drift, the unsupervised models still rank sessions reasonably (average precision stays high) but every score
shifts up, so a cut-off fixed at training time flags most of the traffic. This module re-sets the cut-off every few
minutes from recent scores, without using any labels:

    cut for a time bin = max(trained cut, the (1 - share) quantile of scores of sessions that had finished in the
                             trailing window before the bin began)

where `share` is the share of sessions the trained cut flagged on validation. It can only raise the cut, never lower it,
and it only looks at sessions that ended before the hour began. Its weakness: a real burst of failures that fills the
trailing window raises the cut too, so alerts can be suppressed when they matter most.
"""

import numpy as np

MIN_REFERENCE = 200          # fewer finished sessions than this in the trailing window: keep the trained cut


def adaptive_cuts(score: np.ndarray, start: np.ndarray, end: np.ndarray, known: np.ndarray, target: np.ndarray,
                  base_cut: float, share: float, bin_s: float = 600, trail_s: float = 1800,
                  gate_ratio: float | None = None) -> np.ndarray:
    """One cut per session in `target`.

    score, start, end: arrays over all sessions. `known` are indices of sessions whose scores may be used as reference
    (they must be scored out of sample); `target` are the sessions to be judged. The cut is re-set every `bin_s`
    seconds, using the known sessions whose end time falls in the previous `trail_s` seconds. Nothing from the present
    bin or later is used.

    With `gate_ratio` the raised cut is used only when the trained cut flagged more than `gate_ratio` times `share` of the
    reference sessions (the same alert-rate test the drift monitor uses); otherwise the trained cut stays. This stops the
    rule from suppressing alerts during an ordinary burst of failures.
    """
    t0 = float(start[target].min())
    slot = np.floor((start[target] - t0) / bin_s).astype(int)
    cuts = np.full(len(target), base_cut, dtype=float)
    for h in np.unique(slot):
        begins = t0 + h * bin_s
        window = known[(end[known] < begins) & (end[known] >= begins - trail_s)]
        if len(window) >= MIN_REFERENCE and (gate_ratio is None or (score[window] >= base_cut).mean() > gate_ratio * share):
            cuts[slot == h] = max(base_cut, float(np.quantile(score[window], 1.0 - share)))
    return cuts


def hourly_cuts(score, start, end, known, target, base_cut, share, trail_hours: int = 2) -> np.ndarray:
    """The first version: one cut per hour from the previous `trail_hours` hours. Too slow to react to a one-hour shift."""
    return adaptive_cuts(score, start, end, known, target, base_cut, share, 3600, trail_hours * 3600)
