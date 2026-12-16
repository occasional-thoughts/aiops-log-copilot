"""Turn raw HDFS log lines into events: which block, when, which kind of message, how serious.

A line such as
    081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating
has parts that change every time (the block id, numbers, addresses). Replacing them with placeholders gives
a template, "PacketResponder <NUM> for block <BLK> terminating", and the same kind of message always gets the same
template. Each template is an event id.
"""

import json
import re
from array import array
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

LINE = re.compile(r"^(\d{6}) (\d{6}) \d+ (\w+) (\S+): (.*)$")
BLOCK = re.compile(r"blk_-?\d+")
LEVELS = {"INFO": 0, "WARN": 1, "ERROR": 2, "FATAL": 2}

# Order matters: addresses first (they contain numbers), numbers last.
MASKS = [
    (re.compile(r"/?\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?"), "<IP>"),
    (BLOCK, "<BLK>"),
    (re.compile(r"(?:/[\w\-$]+(?:\.[\w\-$]+)*)+"), "<PATH>"),    # a path never ends with a dot, so "x.jar." keeps its full stop
    (re.compile(r"(?<![\w<])-?\d+(?![\w>])"), "<NUM>"),
]


def mask(content: str) -> str:
    """The message with everything that varies replaced by a placeholder."""
    for pattern, placeholder in MASKS:
        content = pattern.sub(placeholder, content)
    return content


class Clock:
    """Seconds since 1970 for the 'YYMMDD HHMMSS' stamps, without parsing a full date for every line."""

    def __init__(self):
        self.midnight: dict[str, float] = {}

    def __call__(self, date: str, time: str) -> float:
        base = self.midnight.get(date)
        if base is None:
            base = datetime(2000 + int(date[:2]), int(date[2:4]), int(date[4:]), tzinfo=timezone.utc).timestamp()
            self.midnight[date] = base
        return base + int(time[:2]) * 3600 + int(time[2:4]) * 60 + int(time[4:])


def parse_line(line: str, clock: Clock):
    """(seconds, level, content) or None if the line does not look like a log line."""
    found = LINE.match(line)
    if not found:
        return None
    date, time, level, _component, content = found.groups()
    return clock(date, time), LEVELS.get(level, 0), content


def read_log(lines, progress=None):
    """Read log lines into an events table.

    Returns (events, blocks, templates, skipped): the table has one row for every (block, line) pair, `blocks` lists
    the block ids in the order they first appear, `templates` the masked messages, `skipped` the unreadable lines.
    A line that names several blocks counts once for each of them. Lines that name no block are not part of any session.
    """
    clock = Clock()
    block_ids: dict[str, int] = {}
    template_ids: dict[str, int] = {}
    block, time, event, level = array("i"), array("d"), array("h"), array("b")
    skipped = 0
    for n, line in enumerate(lines, 1):
        parsed = parse_line(line.rstrip("\n"), clock)
        if parsed is None:
            skipped += 1
            continue
        seconds, severity, content = parsed
        names = list(dict.fromkeys(BLOCK.findall(content)))     # each block once, in the order named
        if not names:
            continue
        template = mask(content)
        event_id = template_ids.setdefault(template, len(template_ids))
        for name in names:
            block.append(block_ids.setdefault(name, len(block_ids)))
            time.append(seconds)
            event.append(event_id)
            level.append(severity)
        if progress and n % 1_000_000 == 0:
            progress(n, len(block_ids), len(template_ids))
    events = pd.DataFrame({"block": np.frombuffer(block, dtype=np.int32), "time": np.frombuffer(time, dtype=np.float64),
                           "event": np.frombuffer(event, dtype=np.int16), "level": np.frombuffer(level, dtype=np.int8)})
    return events, list(block_ids), list(template_ids), skipped


def read_file(path: Path, progress=None):
    with open(path, errors="replace") as handle:
        return read_log(handle, progress)


def save(events: pd.DataFrame, blocks: list[str], templates: list[str], events_path: Path, meta_path: Path) -> None:
    events_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(events_path, index=False)
    meta_path.write_text(json.dumps({"blocks": blocks, "templates": templates}))


def load(events_path: Path, meta_path: Path):
    meta = json.loads(meta_path.read_text())
    return pd.read_parquet(events_path), meta["blocks"], meta["templates"]
