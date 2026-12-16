import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import models, parse
from aiops.stream import OnlineDetector

TEMPLATES = ["Receiving block <BLK> src: <IP> dest: <IP>", "PacketResponder <NUM> for block <BLK> terminating",
             "Received block <BLK> of size <NUM> from <IP>", "Exception in receiveBlock for block <BLK> java.io.IOException"]


def line(sec, text, level="INFO"):
    return f"081109 20{sec // 60:02d}{sec % 60:02d} 1 {level} dfs.DataNode: {text}"


def booster():
    """A model that learned: sessions containing template 3 (an exception) are anomalous."""
    rng = np.random.default_rng(0)
    n = 800
    counts = rng.poisson(1.5, (n, 4)).astype(float)
    y = (rng.random(n) < 0.2).astype(int)
    counts[y == 1, 3] += 2
    counts[y == 0, 3] = 0
    x = pd.DataFrame(counts, columns=[f"event_{k}" for k in range(4)])
    x["n_events"] = counts.sum(axis=1)
    x["distinct_events"] = (counts > 0).sum(axis=1)
    x["problems"] = counts[:, 3]
    return models.fit_lgbm(x[:600], y[:600], x[600:], y[600:])


def detector(**kw):
    return OnlineDetector(booster(), TEMPLATES, cut=0.5, **kw)


def feed_all(d, lines):
    out = []
    for text in lines:
        out += d.feed(text)
    return out


def test_an_anomalous_session_alerts_once_while_still_open():
    d = detector(checkpoints=(4, 8))
    lines = [line(i, f"Exception in receiveBlock for block blk_1 java.io.IOException") for i in range(10)]
    alerts = feed_all(d, lines)
    assert len(alerts) == 1 and alerts[0].block == "blk_1" and alerts[0].at_event == 4 and alerts[0].reason == "score"
    assert "blk_1" in d.open                                       # alerted before the session closed


def test_a_normal_session_does_not_alert():
    d = detector(checkpoints=(4,))
    lines = [line(i, f"PacketResponder 1 for block blk_2 terminating") for i in range(6)]
    assert feed_all(d, lines) == [] and d.finish() == []


def test_an_unseen_message_type_is_surfaced_not_ignored():
    d = detector()
    alerts = feed_all(d, [line(0, "Receiving block blk_3 src: /10.0.0.1:1 dest: /10.0.0.2:2"), line(1, "Disk controller on sda failed for blk_3")])
    assert len(alerts) == 1 and alerts[0].reason == "novel message" and alerts[0].score is None


def test_idle_sessions_are_closed_and_scored_and_memory_is_released():
    d = detector(checkpoints=(50,), idle_s=100)                    # no checkpoint reached, so only closing can alert
    feed_all(d, [line(0, "Exception in receiveBlock for block blk_4 java.io.IOException")] * 3)
    assert "blk_4" in d.open
    alerts = d.feed(line(3000, "PacketResponder 1 for block blk_5 terminating"))
    alerts += d.close_idle()
    assert "blk_4" not in d.open and d.closed >= 1
    assert any(a.block == "blk_4" for a in alerts)


def test_unreadable_lines_are_ignored():
    d = detector()
    assert d.feed("not a log line") == [] and d.open == {}


def test_a_line_naming_two_blocks_updates_both():
    d = detector()
    d.feed(line(0, "BLOCK* NameSystem.delete: blk_7 blk_8 is added to invalidSet of 10.0.0.1:50010"))
    assert set(d.open) == {"blk_7", "blk_8"}


def test_the_final_verdict_can_come_from_a_different_model_and_cut():
    strict = OnlineDetector(booster(), TEMPLATES, cut=2.0, final_booster=booster(), final_cut=0.5, checkpoints=(4,))
    lines = [line(i, "Exception in receiveBlock for block blk_1 java.io.IOException") for i in range(6)]
    assert feed_all(strict, lines) == []                           # the early cut-off is unreachable, so no early alert
    alerts = strict.finish()
    assert len(alerts) == 1 and alerts[0].reason == "score"       # the final model catches it when the session closes
