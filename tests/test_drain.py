import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops.drain import Drain


def test_same_message_type_gets_one_cluster_with_wildcards():
    d = Drain()
    a = d.add("Received block blk_1 of size 100 from /10.0.0.1")
    b = d.add("Received block blk_2 of size 2048 from /10.0.0.9")
    assert a == b and d.templates() == ["Received block <*> of size <*> from <*>"]


def test_different_message_types_stay_apart():
    d = Drain()
    a = d.add("Received block blk_1 of size 100 from /10.0.0.1")
    b = d.add("PacketResponder 1 for block blk_1 terminating")
    c = d.add("Deleting block blk_1 file /data/x/blk_1")
    assert len({a, b, c}) == 3


def test_a_message_type_never_seen_is_reported_as_novel_without_learning_it():
    d = Drain()
    d.add("Received block blk_1 of size 100 from /10.0.0.1")
    assert d.match("Received block blk_9 of size 7 from /10.0.0.2") == 0
    assert d.match("Disk failure detected on volume sda") is None
    assert len(d.clusters) == 1


def test_wildcards_only_replace_positions_that_differ():
    d = Drain(similarity=0.5)
    d.add("Connection closed by alpha after timeout")
    d.add("Connection closed by beta after timeout")
    assert d.templates() == ["Connection closed by <*> after timeout"]


def test_known_limit_a_changing_word_among_the_first_words_splits_the_cluster():
    d = Drain()
    d.add("Connection from alpha closed")
    d.add("Connection from beta closed")
    assert len(d.clusters) == 2


def test_words_with_digits_do_not_split_the_tree_at_the_top():
    d = Drain()
    ids = {d.add(f"worker{i} started job {i}") for i in range(300)}
    assert len(ids) == 1
