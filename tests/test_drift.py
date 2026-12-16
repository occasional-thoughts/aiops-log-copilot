import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import drift


def traffic(rng, n, mix):
    """Sessions with message 0 once and message 1 repeated 1, 2 or 3 times, chosen by `mix`."""
    counts = np.zeros((n, 4))
    counts[:, 0] = 1
    counts[:, 1] = 1 + rng.choice(len(mix), n, p=mix)
    return counts


def test_psi_is_zero_for_identical_and_large_for_different_mixes():
    a = np.array([100.0, 100.0, 100.0])
    assert drift.psi(a, a) < 1e-9
    assert drift.psi(a, np.array([280.0, 10.0, 10.0])) > 0.25


def test_profiles_tell_a_short_session_from_a_long_one():
    p = drift.profiles(np.array([[1, 1, 0], [1, 3, 0], [1, 1, 0]]))
    assert p[0] == p[2] and p[0] != p[1]


def test_steady_traffic_does_not_trigger_and_the_first_window_has_no_psi():
    rng = np.random.default_rng(0)
    monitor = drift.Monitor(0.02)
    rows = [monitor.update(traffic(rng, 5000, [0.5, 0.3, 0.2]), 0.02, f"h{i}") for i in range(4)]
    assert rows[0]["psi_vs_previous"] is None and not any(r["trigger"] for r in rows)


def test_a_new_workload_mix_triggers_once_then_settles():
    rng = np.random.default_rng(1)
    monitor = drift.Monitor(0.02)
    monitor.update(traffic(rng, 5000, [0.8, 0.1, 0.1]), 0.02)
    shift = monitor.update(traffic(rng, 5000, [0.05, 0.05, 0.9]), 0.02)
    settled = monitor.update(traffic(rng, 5000, [0.05, 0.05, 0.9]), 0.02)
    assert shift["mix_changed"] and shift["trigger"]
    assert not settled["mix_changed"] and not settled["trigger"]


def test_too_many_alerts_triggers_even_if_the_mix_has_settled():
    rng = np.random.default_rng(2)
    monitor = drift.Monitor(0.02)
    monitor.update(traffic(rng, 5000, [0.5, 0.3, 0.2]), 0.02)
    row = monitor.update(traffic(rng, 5000, [0.5, 0.3, 0.2]), 0.30)
    assert row["too_many_alerts"] and row["trigger"] and not row["mix_changed"]


def test_small_windows_are_skipped():
    rng = np.random.default_rng(3)
    assert drift.Monitor(0.02).update(traffic(rng, 10, [1.0]), 0.5)["skipped"]
