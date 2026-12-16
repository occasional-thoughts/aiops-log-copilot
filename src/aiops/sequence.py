"""A next-event model in the style of DeepLog.

It reads a session's events in order and learns to predict which message comes next, trained on normal sessions only.
A normal block of data follows a few usual paths (receive it, store it, report it). A session that does something the
model finds surprising is flagged. Each session also ends with an END token, so a session that stops too early or
carries on too long is surprising as well.

This uses labels only to pick the normal sessions to learn from. It never sees an anomaly in training.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from aiops.config import MAX_SEQUENCE, SEED

IGNORE = -100


class NextEvent(nn.Module):
    def __init__(self, events: int, width: int = 64, layers: int = 2, words: torch.Tensor | None = None):
        """`words` (events x vocabulary, optional) gives each message its word counts. When set, a message's input vector is
        its learned id embedding plus a learned projection of its words, so messages that share words start out alike and
        a message that was rare in training still borrows from related ones (the idea in LogRobust and in Le and Zhang 2022)."""
        super().__init__()
        self.events = events
        self.pad = events + 2                       # tokens: events, then START, END, PAD
        self.embed = nn.Embedding(events + 3, width, padding_idx=self.pad)
        if words is not None:
            table = torch.zeros(events + 3, words.shape[1])
            table[:events] = words
            self.register_buffer("words", table)
            self.project = nn.Linear(words.shape[1], width, bias=False)
        else:
            self.words = None
        self.lstm = nn.LSTM(width, width * 2, num_layers=layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(width * 2, events + 2)      # the next event, or END

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        inputs = self.embed(tokens)
        if self.words is not None:
            inputs = inputs + self.project(self.words[tokens])
        hidden, _ = self.lstm(inputs)
        return self.head(hidden)


def encode(sessions, idx, events: int, max_len: int = MAX_SEQUENCE):
    """Inputs and targets for the sessions `idx`: the input is START plus the events, the target is the events plus END.
    A session longer than `max_len` is cut, and then it has no END target (we do not know when it ended)."""
    start, end, pad = events, events + 1, events + 2
    x = np.full((len(idx), max_len + 1), pad, dtype=np.int64)
    y = np.full((len(idx), max_len + 1), IGNORE, dtype=np.int64)
    for row, i in enumerate(idx):
        seq = sessions.sequence(i)
        if len(seq) > max_len:
            seq = seq[:max_len]
            inputs, targets = [start, *seq[:-1]], list(seq)
        else:
            inputs, targets = [start, *seq], [*seq, end]
        x[row, :len(inputs)] = inputs
        y[row, :len(targets)] = targets
    return torch.from_numpy(x), torch.from_numpy(y)


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def loss_of(net: NextEvent, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = net(x)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=IGNORE)


def fit(train, val, events: int, epochs: int = 12, batch: int = 1024, patience: int = 2, log=print,
        words: torch.Tensor | None = None, seed: int = SEED) -> NextEvent:
    """Train on `train` = (x, y). Stop when the loss on `val` has not improved for `patience` epochs."""
    torch.manual_seed(seed)
    dev = device()
    net = NextEvent(events, words=words).to(dev)
    optimiser = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    (xt, yt), (xv, yv) = train, val
    best, state, waited = float("inf"), None, 0
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(xt))
        for lo in range(0, len(order), batch):
            i = order[lo:lo + batch]
            loss = loss_of(net, xt[i].to(dev), yt[i].to(dev))
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
        net.eval()
        with torch.no_grad():
            check = float(np.mean([loss_of(net, xv[i:i + 4096].to(dev), yv[i:i + 4096].to(dev)).item()
                                   for i in range(0, len(xv), 4096)]))
        log(f"  epoch {epoch + 1:2d}  validation loss on normal sessions {check:.4f}")
        if check < best - 1e-4:
            best, state, waited = check, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= patience:
                break
    net.load_state_dict(state)
    return net.to("cpu").eval()


@torch.no_grad()
def scores(net: NextEvent, x: torch.Tensor, y: torch.Tensor, top: int = 3, batch: int = 4096) -> dict:
    """Three ways to turn a session's surprises into one number (higher is more suspicious):
    the biggest surprise, the mean of the three biggest, the average surprise, and how many events were outside the model's top `top` guesses."""
    out = {"biggest surprise": [], "average surprise": [], "mean of 3 biggest surprises": [], f"misses outside top {top}": []}
    for lo in range(0, len(x), batch):
        xb, yb = x[lo:lo + batch], y[lo:lo + batch]
        logits = net(xb)
        mask = yb != IGNORE
        target = yb.clamp(min=0)
        surprise = -F.log_softmax(logits, dim=-1).gather(2, target[..., None])[..., 0] * mask
        guessed = (logits.topk(top, dim=-1).indices == target[..., None]).any(dim=-1)
        out["biggest surprise"].append(surprise.max(dim=1).values)
        out["average surprise"].append(surprise.sum(dim=1) / mask.sum(dim=1))
        out["mean of 3 biggest surprises"].append(surprise.topk(min(3, surprise.shape[1]), dim=1).values.mean(dim=1))
        out[f"misses outside top {top}"].append(((~guessed) & mask).sum(dim=1).float())
    return {k: torch.cat(v).numpy() for k, v in out.items()}
