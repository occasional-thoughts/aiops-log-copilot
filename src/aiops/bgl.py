"""Read LogHub's BGL (Blue Gene/L supercomputer) log into the same tables the HDFS pipeline uses.

HDFS logs name a block on every line, so a block is a natural session. BGL has no such id: its lines carry a label
(`-` for normal, anything else is an alert category), a time and a node. Sessions here are consecutive windows of
`window` lines, labelled anomalous if any line in the window carries an alert label. This is a common choice in the
literature but it is a choice: other window sizes give different anomaly rates and different scores.

A BGL line looks like
    - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
"""

import re
from array import array

import numpy as np
import pandas as pd
from scipy import sparse

from aiops.parse import LEVELS

LINE = re.compile(r"^(\S+) (\d+) \S+ \S+ \S+ \S+ (\S+) (\S+) (\S+)(?: (.*))?$")      # the message may be empty
MASKS = [
    (re.compile(r"\b[A-Z]\d{2}(?:-[A-Z0-9]+)+(?::[A-Z0-9\-]+)?"), "<NODE>"),       # R02-M1-N0-C:J12-U11
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"\b(?=[0-9a-f]*\d)[0-9a-f]{6,}\b", re.I), "<HEX>"),                 # bare hex words such as register values
    (re.compile(r"/?\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?"), "<IP>"),
    (re.compile(r"(?:/[\w\-$]+(?:\.[\w\-$]+)*)+"), "<PATH>"),
    (re.compile(r"(?<![\w<])-?\d+(?![\w>])"), "<NUM>"),
]
BGL_LEVELS = {"INFO": 0, "WARNING": 1, "ERROR": 2, "SEVERE": 2, "FATAL": 2, "FAILURE": 2}


def mask(content: str) -> str:
    for pattern, placeholder in MASKS:
        content = pattern.sub(placeholder, content)
    return content


RARE = "<rare message>"


def read_log(lines, window: int = 100, min_count: int = 100):
    """(events, blocks, templates, labels, skipped). A block is a window of `window` consecutive readable lines.

    Messages whose masked form occurs fewer than `min_count` times in the whole log share one template, `RARE`:
    BGL has thousands of near-unique variants (11,020 with min_count 5 even after masking numbers), which makes a
    dense count table of 47,000 windows too large. 100 was chosen from the vocabulary size (about 900 templates). This uses counts over the whole log, which is label-free, but it is a choice.
    """
    template_ids: dict[str, int] = {}
    block, time, event, level = array("i"), array("d"), array("i"), array("b")
    label_of: list[int] = []
    skipped = n = 0
    for line in lines:
        found = LINE.match(line.rstrip("\n"))
        if not found:
            skipped += 1
            continue
        tag, seconds, _kind, _component, severity, content = found.groups()
        content = content or ""
        window_id = n // window
        if window_id == len(label_of):
            label_of.append(0)
        label_of[window_id] |= int(tag != "-")
        block.append(window_id)
        time.append(float(seconds))
        event.append(template_ids.setdefault(mask(content), len(template_ids)))
        level.append(BGL_LEVELS.get(severity, LEVELS.get(severity, 0)))
        n += 1
    raw = np.frombuffer(event, dtype=np.int32)
    names = list(template_ids)
    counts = np.bincount(raw, minlength=len(names))
    keep = np.flatnonzero(counts >= min_count)
    remap = np.zeros(len(names), dtype=np.int32)                    # id 0 is RARE; kept templates follow in first-seen order
    remap[keep] = np.arange(1, len(keep) + 1)
    templates = ([RARE] if len(keep) < len(names) else []) + [names[i] for i in keep]
    if len(keep) == len(names):                                     # nothing was folded: no RARE slot needed
        remap[keep] = np.arange(len(keep))
    events = pd.DataFrame({"block": np.frombuffer(block, dtype=np.int32), "time": np.frombuffer(time, dtype=np.float64),
                           "event": remap[raw].astype(np.int32), "level": np.frombuffer(level, dtype=np.int8)})
    return events, [f"window_{i}" for i in range(len(label_of))], templates, np.array(label_of), skipped


WORD = re.compile(r"<[a-z]+>|[a-z]+")


def read_words(lines, window: int = 100, min_lines: int = 200):
    """(counts, vocabulary): a sparse (windows x words) table of how often each word appears in each window's messages.

    This is the "semantic" view argued for by LogRobust (Zhang et al., FSE 2019) and by Le and Zhang (ICSE 2022): two
    different messages that share words ("instruction cache parity error corrected", "data cache parity error
    corrected") look alike, and a message never seen before still shares words with ones that were. Template ids cannot
    do that, which is why `read_log` has to fold rare messages into one `RARE` slot. Windows match `read_log`'s: the
    same lines are skipped and window i is lines i*window .. (i+1)*window of the readable ones. Words are the
    lower-cased alphabetic tokens of the masked message plus the mask placeholders; a word must occur on at least
    `min_lines` lines of the whole log (label-free, like the RARE rule, but it does look at the test period's text).
    """
    message_id: dict[str, int] = {}
    per_line = array("i")
    for line in lines:
        found = LINE.match(line.rstrip("\n"))
        if not found:
            continue
        per_line.append(message_id.setdefault(mask(found.groups()[-1] or ""), len(message_id)))
    messages = np.frombuffer(per_line, dtype=np.int32)
    n_messages = len(message_id)
    word_id: dict[str, int] = {}
    rows, cols = [], []
    for text, m in message_id.items():
        for w in set(WORD.findall(text.lower())):
            rows.append(m)
            cols.append(word_id.setdefault(w, len(word_id)))
    by_message = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_messages, len(word_id)))
    windows = np.arange(len(messages)) // window
    line_counts = sparse.csr_matrix((np.ones(len(messages), dtype=np.float32), (windows, messages)),
                                    shape=(windows[-1] + 1, n_messages))
    counts = (line_counts @ by_message).tocsc()
    lines_with_word = np.asarray(sparse.csr_matrix((np.ones(len(messages), dtype=np.float32), (np.arange(len(messages)), messages)),
                                                   shape=(len(messages), n_messages)).sum(axis=0)).ravel() @ by_message
    keep = np.flatnonzero(np.asarray(lines_with_word).ravel() >= min_lines)
    names = sorted(word_id, key=word_id.get)
    return counts[:, keep].tocsr(), [names[i] for i in keep]


def template_words(templates: list[str], vocabulary: list[str]) -> np.ndarray:
    """(templates x vocabulary) word counts of each template's text, for `sequence.NextEvent(words=...)`. The shared
    `RARE` template has no single text, so its row is empty and it keeps only its id embedding."""
    column = {w: i for i, w in enumerate(vocabulary)}
    table = np.zeros((len(templates), len(vocabulary)), dtype=np.float32)
    for row, text in enumerate(templates):
        if text == RARE:
            continue
        for w in WORD.findall(text.lower()):
            if w in column:
                table[row, column[w]] += 1
    return np.log1p(table)
