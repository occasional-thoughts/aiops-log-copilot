import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import recalibrate


def world(n=6000, shift_from_hour=3, shift=5.0, seed=0):
    rng = np.random.default_rng(seed)
    start = np.sort(rng.uniform(0, 6 * 3600, n))
    end = start + 30
    score = rng.normal(0, 1, n) + np.where(start >= shift_from_hour * 3600, shift, 0.0)
    return score, start, end


def test_cut_stays_at_the_trained_cut_when_nothing_drifts():
    score, start, end = world(shift=0.0)
    idx = np.arange(len(score))
    cuts = recalibrate.hourly_cuts(score, start, end, idx, idx, base_cut=2.0, share=0.02)
    assert (cuts >= 2.0).all() and np.median(cuts) < 2.3          # 98th percentile of N(0,1) is about 2.05


def test_cut_rises_after_the_scores_shift_up_and_never_falls_below_the_trained_cut():
    score, start, end = world(shift=5.0)
    idx = np.arange(len(score))
    cuts = recalibrate.hourly_cuts(score, start, end, idx, idx, base_cut=2.0, share=0.02)
    late = start >= 5 * 3600                                       # two full hours after the shift
    assert cuts[late].min() > 6.0
    assert (cuts >= 2.0).all()


def test_only_the_past_is_used():
    score, start, end = world(shift=0.0)
    idx = np.arange(len(score))
    before = recalibrate.hourly_cuts(score, start, end, idx, idx, 2.0, 0.02)
    changed = score.copy()
    changed[start >= 4 * 3600] += 100.0                            # change the scores of the last two hours only
    after = recalibrate.hourly_cuts(changed, start, end, idx, idx, 2.0, 0.02)
    early = start < 4 * 3600
    assert np.array_equal(before[early], after[early])             # earlier cuts do not move


def test_a_thin_trailing_window_keeps_the_trained_cut():
    score, start, end = world(n=50)
    idx = np.arange(len(score))
    assert (recalibrate.hourly_cuts(score, start, end, idx, idx, 2.0, 0.02) == 2.0).all()


def test_finer_bins_react_inside_the_first_hour_of_a_shift():
    score, start, end = world(shift=5.0, shift_from_hour=3)
    idx = np.arange(len(score))
    slow = recalibrate.hourly_cuts(score, start, end, idx, idx, 2.0, 0.02)
    fast = recalibrate.adaptive_cuts(score, start, end, idx, idx, 2.0, 0.02, bin_s=600, trail_s=1800)
    first_hour = (start >= 3 * 3600 + 1800) & (start < 4 * 3600)   # the last half of the first drifted hour
    assert slow[first_hour].max() < 3.0 and fast[first_hour].min() > 6.0


def test_gate_leaves_the_cut_alone_unless_the_alert_rate_has_blown_up():
    score, start, end = world(shift=0.0)
    idx = np.arange(len(score))
    cuts = recalibrate.adaptive_cuts(score, start, end, idx, idx, 2.0, 0.02, gate_ratio=3.0)
    assert (cuts == 2.0).all()                                       # about 2% flagged: no drift, no change
    score, start, end = world(shift=5.0)
    cuts = recalibrate.adaptive_cuts(score, start, end, idx, idx, 2.0, 0.02, gate_ratio=3.0)
    assert cuts[start >= 5 * 3600].min() > 6.0                       # nearly everything flagged: raised
