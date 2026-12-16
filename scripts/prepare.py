"""Read the raw HDFS log into events and save them.

    python scripts/prepare.py             # expects data/raw/HDFS_v1/HDFS.log
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import parse
from aiops.config import EVENTS, META, RAW


def main() -> None:
    log = RAW / "HDFS.log"
    if not log.exists():
        sys.exit(f"{log} not found. Download and unzip HDFS_v1 from LogHub first (see README).")
    start = time.time()
    events, blocks, templates, skipped = parse.read_file(
        log, progress=lambda n, b, t: print(f"  {n:,} lines, {b:,} blocks, {t} templates so far", flush=True))
    parse.save(events, blocks, templates, EVENTS, META)
    print(f"{len(events):,} events, {len(blocks):,} blocks, {len(templates)} templates, {skipped} lines skipped "
          f"in {time.time() - start:.0f} s")
    for i, template in enumerate(templates):
        print(f"  {i:3d}  {template}")


if __name__ == "__main__":
    main()
