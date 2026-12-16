import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import explain, models, runbook
from aiops.config import META


def test_runbook_notes_by_kind_of_message():
    assert runbook.lookup("writeBlock <BLK> received exception java.io.IOException: Connection reset by peer").category == "network"
    assert runbook.lookup("PacketResponder <NUM> for block <BLK> terminating").category == "normal flow"
    assert runbook.lookup("Exception in receiveBlock for block <BLK> java.io.EOFException").category == "connection closed"
    assert runbook.lookup("something nobody wrote a note for").category == runbook.UNCLASSIFIED


@pytest.mark.skipif(not META.exists(), reason="needs the parsed HDFS data")
def test_every_real_template_has_a_note():
    templates = json.loads(META.read_text())["templates"]
    missing = [t for t in templates if runbook.lookup(t).category == runbook.UNCLASSIFIED]
    assert not missing, missing


def test_contributions_add_up_to_the_model_score_and_name_the_right_feature():
    rng = np.random.default_rng(1)
    n = 600
    x = pd.DataFrame(rng.poisson(2, (n, 4)).astype(float), columns=[f"event_{k}" for k in range(4)])
    y = (rng.random(n) < 0.15).astype(int)
    x.loc[y == 1, "event_2"] += 6                                   # anomalies repeat message 2
    booster = models.fit_lgbm(x[:400], y[:400], x[400:], y[400:])
    pushes, base = explain.contributions(booster, x[400:])
    raw = booster.predict(x[400:], raw_score=True)
    assert np.allclose(pushes.sum(axis=1) + base, raw, atol=1e-6)
    one = x[400:][y[400:] == 1].iloc[[0]]
    reasons = explain.top_reasons(booster, one, ["a", "b", "c", "d"])
    assert reasons and reasons[0]["feature"] == "event_2" and reasons[0]["template"] == "c"
