"""Checks on the sequence model with made-up sessions. They test the code; the numbers mean nothing."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import sequence
from aiops.sessions import Sessions

EVENTS = 4


def made_up(seqs):
    flat = np.concatenate([np.array(s, dtype=np.int16) for s in seqs])
    bounds = np.r_[0, np.cumsum([len(s) for s in seqs])]
    n = len(seqs)
    return Sessions(blocks=[str(i) for i in range(n)], start=np.arange(n, dtype=float), end=np.arange(n, dtype=float),
                    counts=np.zeros((n, EVENTS), dtype=np.float32), problems=np.zeros(n), flat=flat, bounds=bounds)


def test_input_is_start_plus_events_and_target_is_events_plus_end():
    x, y = sequence.encode(made_up([[2, 0, 1]]), [0], EVENTS, max_len=5)
    start, end, pad = EVENTS, EVENTS + 1, EVENTS + 2
    assert x[0].tolist() == [start, 2, 0, 1, pad, pad]
    assert y[0].tolist() == [2, 0, 1, end, sequence.IGNORE, sequence.IGNORE]


def test_a_long_session_is_cut_and_has_no_end_target():
    x, y = sequence.encode(made_up([[0, 1, 2, 3, 0, 1]]), [0], EVENTS, max_len=4)
    assert x[0].tolist() == [EVENTS, 0, 1, 2, EVENTS + 2]
    assert y[0].tolist() == [0, 1, 2, 3, sequence.IGNORE]


def test_model_learns_a_usual_path_and_is_surprised_by_a_different_one():
    usual = [[0, 1, 2, 3]] * 300
    odd = [[0, 2, 1, 3], [0, 1, 1, 1, 1, 3], [3, 2, 1, 0]]
    s = made_up(usual + odd)
    train = sequence.encode(s, range(200), EVENTS, 8)
    val = sequence.encode(s, range(200, 300), EVENTS, 8)
    net = sequence.fit(train, val, EVENTS, epochs=15, batch=64, log=lambda *_: None)
    x, y = sequence.encode(s, [0, 300, 301, 302], EVENTS, 8)
    result = sequence.scores(net, x, y, top=1)             # with only 6 tokens, a top-3 guess would almost always hit
    for name, value in result.items():
        assert value[1:].min() > value[0], name           # each odd session scores above the usual one
