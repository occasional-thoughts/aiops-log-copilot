"""Which machines does each session touch?

A log line can name machines (the source and destination of a transfer, the datanodes holding a block). Reading those
addresses lets us ask whether anomalies pile up on particular machines, which is the usual first step in a root-cause
search. The port is dropped, because a client's port changes with every connection but the machine does not.
"""

import re
from array import array

import numpy as np
import pandas as pd

from aiops.parse import BLOCK, LINE, Clock

IP = re.compile(r"(\d{1,3}(?:\.\d{1,3}){3})(?::\d+)?")


def scan(lines, blocks: list[str]):
    """(table, machines): one row per (session, machine, time), duplicates within a line removed.

    `blocks` must be the same ordered list the events were built from, so session numbers line up.
    """
    index = {name: i for i, name in enumerate(blocks)}
    machines: dict[str, int] = {}
    session, machine, time = array("i"), array("i"), array("d")
    clock = Clock()
    for line in lines:
        found = LINE.match(line.rstrip("\n"))
        if not found:
            continue
        date, hms, _level, _component, content = found.groups()
        addresses = list(dict.fromkeys(IP.findall(content)))
        if not addresses:
            continue
        names = [index[n] for n in dict.fromkeys(BLOCK.findall(content)) if n in index]
        if not names:
            continue
        seconds = clock(date, hms)
        for i in names:
            for address in addresses:
                session.append(i)
                machine.append(machines.setdefault(address, len(machines)))
                time.append(seconds)
    table = pd.DataFrame({"session": np.frombuffer(session, dtype=np.int32), "machine": np.frombuffer(machine, dtype=np.int32),
                          "time": np.frombuffer(time, dtype=np.float64)})
    return table, list(machines)


def session_machines(table: pd.DataFrame) -> pd.DataFrame:
    """One row per (session, machine) with the first time that pair appears."""
    return table.groupby(["session", "machine"], as_index=False)["time"].min()
