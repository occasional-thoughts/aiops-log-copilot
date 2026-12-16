"""Online detection: feed log lines one at a time, get alerts while sessions are still open.

A batch detector sees a finished session. An operator wants to hear about a problem while it is happening, so this
keeps one open session per block and scores it at checkpoints (after its 4th, 8th, 16th, 32nd event), and again when
it goes quiet. Each session alerts at most once.

Unseen message types: if a line's masked message is not one the model knows, it cannot be counted in the model's
features. It is not silently dropped. The session is marked `novel`, and a novel session is surfaced for review
whatever its score, because the model has no basis for judging it.

Memory stays bounded: a session is removed when it closes (idle for `idle_s` seconds of log time).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from aiops import parse


@dataclass
class Alert:
    block: str
    at_event: int          # how many of the session's events had been seen
    at_time: float         # log time of the event that triggered the alert
    started: float         # log time of the session's first event
    score: float | None
    reason: str            # "score" or "novel message"


@dataclass
class Open:
    counts: np.ndarray
    started: float
    last: float
    n: int = 0
    problems: int = 0
    novel: int = 0
    alerted: bool = False
    checked: int = 0


@dataclass
class OnlineDetector:
    booster: object                 # scores a session's first events at the checkpoints
    templates: list[str]
    cut: float                      # strict cut-off for those early scores
    final_booster: object = None    # scores the whole session when it closes (default: the same model)
    final_cut: float | None = None
    checkpoints: tuple[int, ...] = (4, 8, 16, 32)
    idle_s: float = 600.0
    open: dict = field(default_factory=dict)
    clock: parse.Clock = field(default_factory=parse.Clock)
    now: float = 0.0
    sweep_at: float = 0.0
    closed: int = 0

    def __post_init__(self):
        self.index = {t: i for i, t in enumerate(self.templates)}
        self.columns = [f"event_{k}" for k in range(len(self.templates))] + ["n_events", "distinct_events", "problems"]

    def _score(self, s: Open, final: bool) -> float:
        row = np.concatenate([s.counts, [s.n, (s.counts > 0).sum(), s.problems]]).reshape(1, -1)
        model = self.final_booster if final and self.final_booster is not None else self.booster
        return float(model.predict(pd.DataFrame(row, columns=self.columns))[0])

    def _judge(self, block: str, s: Open, at_time: float, final: bool) -> Alert | None:
        if s.alerted:
            return None
        if s.novel:
            s.alerted = True
            return Alert(block, s.n, at_time, s.started, None, "novel message")
        score = self._score(s, final)
        cut = self.final_cut if final and self.final_cut is not None else self.cut
        if score >= cut:
            s.alerted = True
            return Alert(block, s.n, at_time, s.started, score, "score")
        return None

    def feed(self, line: str) -> list[Alert]:
        """Take one raw log line. Returns the alerts it caused (usually none)."""
        parsed = parse.parse_line(line.rstrip("\n"), self.clock)
        if parsed is None:
            return []
        seconds, level, content = parsed
        self.now = max(self.now, seconds)
        out: list[Alert] = []
        blocks = list(dict.fromkeys(parse.BLOCK.findall(content)))
        if blocks:
            event = self.index.get(parse.mask(content))
            for block in blocks:
                s = self.open.get(block)
                if s is None:
                    s = self.open[block] = Open(np.zeros(len(self.templates), dtype=np.float32), seconds, seconds)
                s.last = seconds
                s.n += 1
                s.problems += level > 0
                if event is None:
                    s.novel += 1
                else:
                    s.counts[event] += 1
                if s.n in self.checkpoints or (s.novel and not s.alerted):
                    alert = self._judge(block, s, seconds, final=False)
                    if alert:
                        out.append(alert)
        if self.now - self.sweep_at >= 60:
            out += self.close_idle()
        return out

    def close_idle(self) -> list[Alert]:
        """Close sessions quiet for `idle_s` seconds, scoring them one last time."""
        self.sweep_at = self.now
        out = []
        for block in [b for b, s in self.open.items() if self.now - s.last >= self.idle_s]:
            s = self.open.pop(block)
            self.closed += 1
            alert = self._judge(block, s, s.last, final=True)
            if alert:
                out.append(alert)
        return out

    def finish(self) -> list[Alert]:
        """End of input: close every open session."""
        out = []
        for block in list(self.open):
            s = self.open.pop(block)
            self.closed += 1
            alert = self._judge(block, s, s.last, final=True)
            if alert:
                out.append(alert)
        return out
