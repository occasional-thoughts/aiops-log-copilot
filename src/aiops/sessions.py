"""Group events into sessions (one per block), label them, and split them by time.

A session is everything the log says about one block of data, in time order. A session is the unit that is
normal or anomalous, so it is the unit the models score.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Sessions:
    blocks: list[str]
    start: np.ndarray            # seconds of the first event
    end: np.ndarray              # seconds of the last event
    counts: np.ndarray           # (sessions, templates): how many times each message appears
    problems: np.ndarray         # lines logged as WARN or ERROR
    flat: np.ndarray             # every session's event ids, one after the other
    bounds: np.ndarray           # session i is flat[bounds[i]:bounds[i + 1]]
    times: np.ndarray | None = None   # seconds of every event, in the same order as `flat`
    bad: np.ndarray | None = None     # 1 for every event logged as WARN or ERROR, in the same order as `flat`

    def __len__(self) -> int:
        return len(self.blocks)

    def sequence(self, i: int) -> np.ndarray:
        return self.flat[self.bounds[i]:self.bounds[i + 1]]

    def prefix(self, length: int):
        """(counts, problems) over only the first `length` events of every session."""
        n, k = len(self), self.counts.shape[1]
        owner = np.repeat(np.arange(n), np.diff(self.bounds))
        keep = (np.arange(len(self.flat)) - self.bounds[owner]) < length
        counts = np.bincount(owner[keep] * k + self.flat[keep].astype(np.int64), minlength=n * k).reshape(n, k)
        return counts.astype(np.float32), np.bincount(owner[keep], weights=self.bad[keep], minlength=n)

    def lengths(self) -> np.ndarray:
        return np.diff(self.bounds)

    def timeline(self, i: int) -> list[tuple[float, int]]:
        """(seconds since the session's first event, event id) for each event."""
        times = self.times[self.bounds[i]:self.bounds[i + 1]]
        return [(float(t - times[0]), int(e)) for t, e in zip(times, self.sequence(i))]


def build(events: pd.DataFrame, blocks: list[str], template_count: int) -> Sessions:
    n = len(blocks)
    order = np.lexsort((events["time"].to_numpy(), events["block"].to_numpy()))   # by block, then time; ties keep file order
    b = events["block"].to_numpy()[order].astype(np.int64)
    t = events["time"].to_numpy()[order]
    e = events["event"].to_numpy()[order].astype(np.int64)
    bad = (events["level"].to_numpy()[order] > 0).astype(float)
    bounds = np.searchsorted(b, np.arange(n + 1))
    counts = np.bincount(b * template_count + e, minlength=n * template_count).reshape(n, template_count)
    return Sessions(blocks=blocks, start=t[bounds[:-1]], end=t[bounds[1:] - 1], counts=counts.astype(np.float32),
                    problems=np.bincount(b, weights=bad, minlength=n), flat=e.astype(np.int16), bounds=bounds, times=t, bad=bad.astype(np.int8))


def read_labels(path: Path, blocks: list[str]) -> np.ndarray:
    """1 for an anomalous block, 0 for a normal one, in the order of `blocks`. Blocks without a label count as normal."""
    table = pd.read_csv(path)
    anomalous = set(table.loc[table["Label"] == "Anomaly", "BlockId"])
    return np.array([int(name in anomalous) for name in blocks])


def split_by_time(start: np.ndarray, fractions=(0.6, 0.2, 0.2)):
    """Indices of train, validation and test sessions. The oldest sessions train and the newest test,
    so a model is never judged on something that happened before what it learned from."""
    order = np.argsort(start, kind="stable")
    cut_a = int(len(order) * fractions[0])
    cut_b = int(len(order) * (fractions[0] + fractions[1]))
    return order[:cut_a], order[cut_a:cut_b], order[cut_b:]
