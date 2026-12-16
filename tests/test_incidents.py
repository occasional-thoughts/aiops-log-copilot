import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import incidents


def make(n=4000, machines=20, seed=0):
    """Each session touches 3 random machines. Machine 7 has a burst in window 3 where most of its sessions alert."""
    rng = np.random.default_rng(seed)
    start = rng.uniform(0, 8 * incidents.WINDOW_S, n)
    touched = np.array([rng.choice(machines, 3, replace=False) for _ in range(n)])
    alert = rng.random(n) < 0.02
    burst = (touched == 7).any(axis=1) & (start // incidents.WINDOW_S == 3)
    alert[burst & (rng.random(n) < 0.9)] = True
    session = np.repeat(np.arange(n), 3)
    return session, touched.ravel(), start, alert, burst


def test_a_burst_becomes_one_incident_on_the_right_machine():
    session, machine, start, alert, burst = make()
    found, isolated = incidents.find(session, machine, start, alert, 20)
    assert len(found) == 1 and found[0].machine == 7 and found[0].first_window == 3
    assert found[0].size >= 0.8 * burst.sum()
    assert len(found[0].alerts) + len(isolated) == alert.sum()


def test_collateral_machines_are_not_reported_separately():
    session, machine, start, alert, _ = make()
    found, _ = incidents.find(session, machine, start, alert, 20)
    assert {i.machine for i in found} == {7}


def test_no_burst_means_no_incident():
    rng = np.random.default_rng(1)
    n = 4000
    session = np.repeat(np.arange(n), 3)
    machine = rng.integers(0, 20, n * 3)
    found, isolated = incidents.find(session, machine, rng.uniform(0, 7200, n), rng.random(n) < 0.03, 20)
    assert found == [] and len(isolated) > 0


def test_neighbouring_windows_on_one_machine_merge():
    session, machine, start, alert, burst = make()
    window = start // incidents.WINDOW_S
    later = (machine.reshape(-1, 3) == 7).any(axis=1) & (window == 4)
    alert[later & (np.random.default_rng(2).random(len(alert)) < 0.9)] = True
    found, _ = incidents.find(session, machine, start, alert, 20)
    assert len(found) == 1 and (found[0].first_window, found[0].last_window) == (3, 4)
