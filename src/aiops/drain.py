"""A log template miner in the style of Drain (He et al., 2017), written from scratch.

Why it matters: the mask-based parser in `parse.py` works because HDFS messages are tidy. A parser for unknown
systems has to learn message types from the lines themselves, and cope with message types it has never seen.

How it works: lines are grouped first by their number of words, then by their first few words (a word that contains a
digit is treated as a variable), down to a small list of clusters. A line joins the most similar cluster in that list
if it is similar enough, and positions where the words differ become the wildcard `<*>`. Otherwise it starts a new
cluster.
"""

import re
from dataclasses import dataclass, field

WILD = "<*>"
HAS_DIGIT = re.compile(r"\d")
PRE = [(re.compile(r"blk_-?\d+"), WILD), (re.compile(r"/?\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?"), WILD)]


@dataclass
class Cluster:
    id: int
    tokens: list[str]
    size: int = 1


@dataclass
class Drain:
    depth: int = 4                 # levels of the tree below the length level (the leaf list is the last)
    similarity: float = 0.5        # share of words that must match for a line to join a cluster
    max_children: int = 100        # a node with this many children sends further new words to the wildcard branch
    clusters: list[Cluster] = field(default_factory=list)
    root: dict = field(default_factory=dict)

    @staticmethod
    def tokens(line: str) -> list[str]:
        for pattern, replacement in PRE:
            line = pattern.sub(replacement, line)
        return line.split()

    def _path(self, tokens: list[str], create: bool):
        """The list of clusters this line would be compared with, or None when the tree has no such branch."""
        node = self.root.get(len(tokens))
        if node is None:
            if not create:
                return None
            node = self.root.setdefault(len(tokens), {})
        for level in range(min(self.depth - 1, len(tokens))):
            word = tokens[level]
            key = WILD if HAS_DIGIT.search(word) else word
            if key in node:
                node = node[key]
            elif not create:
                node = node.get(WILD)
                if node is None:
                    return None
            elif len(node) >= self.max_children:
                node = node.setdefault(WILD, {})
            else:
                node = node.setdefault(key, {})
        return node.setdefault("leaf", []) if create else node.get("leaf")

    def _best(self, group: list[Cluster], tokens: list[str]):
        best, best_sim, best_wild = None, -1.0, -1
        for cluster in group:
            same = sum(1 for a, b in zip(cluster.tokens, tokens) if a == b)
            wild = sum(1 for a in cluster.tokens if a == WILD)
            sim = same / len(tokens)
            if sim > best_sim or (sim == best_sim and wild > best_wild):
                best, best_sim, best_wild = cluster, sim, wild
        return best, best_sim

    def add(self, line: str) -> int:
        """Learn from a line and return the id of its cluster."""
        tokens = self.tokens(line)
        group = self._path(tokens, create=True)
        cluster, sim = self._best(group, tokens)
        if cluster is not None and sim >= self.similarity:
            cluster.tokens = [a if a == b else WILD for a, b in zip(cluster.tokens, tokens)]
            cluster.size += 1
            return cluster.id
        cluster = Cluster(len(self.clusters), tokens)
        self.clusters.append(cluster)
        group.append(cluster)
        return cluster.id

    def match(self, line: str) -> int | None:
        """The cluster a line belongs to without learning from it, or None if it is a message type never seen."""
        tokens = self.tokens(line)
        group = self._path(tokens, create=False)
        if not group:
            return None
        cluster, sim = self._best(group, tokens)
        return cluster.id if cluster is not None and sim >= self.similarity else None

    def templates(self) -> list[str]:
        return [" ".join(c.tokens) for c in self.clusters]
