"""Checks on a tiny made-up log. These test the code, not the models: the numbers mean nothing."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import evaluate, models, parse, sessions

LOG = """\
081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_111 terminating
081109 203615 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/hadoop/mapred/system/job_1.jar. blk_111
081109 203616 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_111 src: /10.250.19.102:54106 dest: /10.250.19.102:50010
081109 203617 99 WARN dfs.DataNode$DataXceiver: Exception while serving blk_222 to /10.250.11.85:50010
081109 203618 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/hadoop/mapred/system/job_2.jar. blk_222
081109 203619 148 INFO dfs.DataNode$PacketResponder: PacketResponder 2 for block blk_222 terminating
this is not a log line
081109 203620 5 INFO dfs.FSNamesystem: heartbeat with no block
"""


def events():
    return parse.read_log(LOG.splitlines())


def test_changing_parts_become_placeholders():
    assert parse.mask("Receiving block blk_-5 src: /10.250.19.102:54106 dest: /10.250.19.102:50010") == \
        "Receiving block <BLK> src: <IP> dest: <IP>"
    assert parse.mask("PacketResponder 12 for block blk_1 terminating") == "PacketResponder <NUM> for block <BLK> terminating"
    assert parse.mask("allocateBlock: /mnt/hadoop/mapred/system/job_1.jar. blk_9") == "allocateBlock: <PATH>. <BLK>"


def test_same_kind_of_message_gets_the_same_template():
    table, blocks, templates, skipped = events()
    assert blocks == ["blk_111", "blk_222"]
    assert len(templates) == 4                  # responder, allocate, receiving, exception (allocate appears twice)
    assert skipped == 1                         # the junk line; the line with no block is read but not kept
    assert len(table) == 6


def test_lines_without_a_block_belong_to_no_session():
    table, *_ = events()
    assert not (table["time"] == parse.Clock()("081109", "203620")).any()


def test_one_line_naming_two_blocks_counts_for_both():
    table, blocks, _, _ = parse.read_log(["081109 203615 1 INFO dfs.X: Deleting blk_1 and blk_2 now"])
    assert blocks == ["blk_1", "blk_2"] and len(table) == 2


def test_sessions_are_in_time_order_with_counts():
    table, blocks, templates, _ = events()
    s = sessions.build(table, blocks, len(templates))
    assert len(s) == 2
    assert list(s.sequence(0)) == [0, 1, 2]                       # block 111: responder, allocate, receiving
    assert s.counts.sum() == 6
    assert s.problems.tolist() == [0.0, 1.0]                      # only block 222 has a WARN
    assert s.end[0] - s.start[0] == 1.0


def test_out_of_order_lines_are_sorted_by_time():
    lines = ["081109 203630 1 INFO dfs.X: second blk_9", "081109 203610 1 INFO dfs.X: first blk_9"]
    table, blocks, templates, _ = parse.read_log(lines)
    s = sessions.build(table, blocks, len(templates))
    assert list(s.sequence(0)) == [1, 0]


def test_split_is_by_time_and_never_mixes():
    start = np.array([50.0, 10.0, 30.0, 20.0, 40.0, 60.0, 70.0, 80.0, 90.0, 100.0])
    train, val, test = sessions.split_by_time(start, (0.6, 0.2, 0.2))
    assert start[train].max() < start[val].min() and start[val].max() < start[test].min()
    assert sorted(np.concatenate([train, val, test])) == list(range(10))


def test_labels(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("BlockId,Label\nblk_111,Normal\nblk_222,Anomaly\n")
    assert sessions.read_labels(path, ["blk_111", "blk_222", "blk_333"]).tolist() == [0, 1, 0]


def test_precision_recall_f1():
    truth = np.array([1, 1, 0, 0, 0, 1])
    flagged = np.array([1, 0, 1, 0, 0, 1])
    r = evaluate.precision_recall_f1(truth, flagged)
    assert r["precision"] == 2 / 3 and r["recall"] == 2 / 3 and abs(r["f1"] - 2 / 3) < 1e-9


def test_best_cut_is_chosen_on_the_data_it_is_given():
    truth = np.array([0] * 90 + [1] * 10)
    score = np.r_[np.linspace(0, 0.5, 90), np.linspace(0.6, 1, 10)]
    cut = evaluate.best_cut(truth, score)
    assert 0.5 <= cut <= 0.65
    assert evaluate.report(truth, score, cut)["recall"] == 1.0


def test_models_run_end_to_end_on_made_up_sessions():
    rng = np.random.default_rng(0)
    n, k = 400, 6
    counts = rng.poisson(2, (n, k)).astype(np.float32)
    y = (rng.random(n) < 0.1).astype(int)
    counts[y == 1, 0] += 8                                       # anomalies repeat message 0
    s = sessions.Sessions(blocks=[f"b{i}" for i in range(n)], start=np.arange(n, dtype=float), end=np.arange(n) + 5.0,
                          counts=counts, problems=(y * 2.0), flat=np.zeros(1, dtype=np.int16), bounds=np.zeros(n + 1, dtype=int))
    train, val, test = sessions.split_by_time(s.start)
    x = {k_: models.features(s, p) for k_, p in (("train", train), ("val", val), ("test", test))}
    forest = models.fit_isolation_forest(x["train"])
    assert models.isolation_score(forest, x["test"]).shape == (len(test),)
    booster = models.fit_lgbm(x["train"], y[train], x["val"], y[val])
    assert booster.predict(x["test"]).shape == (len(test),)
    assert models.rule_score(s, test).tolist() == (y[test] > 0).astype(float).tolist()


def test_prefix_counts_use_only_the_first_events_and_equal_the_full_counts_when_long_enough():
    import numpy as np
    from aiops import models

    table, blocks, templates, _ = events()
    s = sessions.build(table, blocks, len(templates))
    counts, problems = s.prefix(1)
    assert counts.sum(axis=1).tolist() == [1.0, 1.0]
    assert counts[0, s.sequence(0)[0]] == 1                          # the first event of block 111, and nothing else
    full, full_problems = s.prefix(10_000)
    assert np.array_equal(full, s.counts) and np.array_equal(full_problems, s.problems)
    assert models.prefix_features(s, 2).shape[0] == len(s)
    assert models.prefix_features(s, 10_000)["n_events"].tolist() == s.counts.sum(axis=1).tolist()
    assert s.lengths().tolist() == [3, 3]
