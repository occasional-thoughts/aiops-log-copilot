import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import nodes

LOG = """081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_1 src: /10.0.0.1:54106 dest: /10.0.0.2:50010
081109 203519 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/x/job.jar. blk_1
081109 203520 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_2 src: /10.0.0.1:99 dest: /10.0.0.3:50010
081109 203521 20 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.0.0.2:50010 is added to blk_1 size 67108864
081109 203522 20 INFO dfs.FSNamesystem: BLOCK* NameSystem.delete: blk_1 blk_2 is added to invalidSet of 10.0.0.2:50010
not a log line
""".splitlines()


def test_scan_finds_machines_per_session_and_drops_ports():
    table, machines = nodes.scan(LOG, ["blk_1", "blk_2"])
    pairs = nodes.session_machines(table)
    seen = {(int(r.session), machines[int(r.machine)]) for r in pairs.itertuples()}
    assert seen == {(0, "10.0.0.1"), (0, "10.0.0.2"), (1, "10.0.0.1"), (1, "10.0.0.3"), (1, "10.0.0.2")}


def test_lines_without_a_known_block_or_address_are_ignored():
    table, machines = nodes.scan(["081109 203521 20 INFO x: hello 10.0.0.9", "081109 203521 20 INFO x: blk_9 only"], ["blk_1"])
    assert len(table) == 0 and machines == []


def test_a_line_naming_two_blocks_counts_for_both():
    table, _ = nodes.scan([LOG[4]], ["blk_1", "blk_2"])
    assert sorted(set(table["session"])) == [0, 1]
