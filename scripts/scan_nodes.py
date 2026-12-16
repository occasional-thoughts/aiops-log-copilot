"""Read the machine addresses of every session from the raw log.

    python scripts/scan_nodes.py     # writes data/nodes.parquet and data/machines.json
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import nodes, parse
from aiops.config import DATA, META, RAW


def main() -> None:
    blocks = json.loads(META.read_text())["blocks"]
    start = time.time()
    with open(RAW / "HDFS.log", errors="replace") as handle:
        table, machines = nodes.scan(handle, blocks)
    pairs = nodes.session_machines(table)
    pairs.to_parquet(DATA / "nodes.parquet", index=False)
    (DATA / "machines.json").write_text(json.dumps(machines))
    print(f"{len(machines)} machines, {len(pairs):,} (session, machine) pairs, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
