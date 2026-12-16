"""A short handwritten note for each kind of log message.

The notes say what a message type usually means in a Hadoop file system and what an engineer would normally look at
next. They are general knowledge about this kind of system, not findings about this cluster: a note is a place to
start looking, not a diagnosis. Rules are matched in order, and the first match wins.
"""

import re
from dataclasses import dataclass

UNCLASSIFIED = "unclassified"


@dataclass(frozen=True)
class Note:
    category: str
    meaning: str
    check: str


RULES: list[tuple[str, Note]] = [
    (r"Connection reset by peer", Note("network", "The other side closed the connection abruptly.",
                                       "Check the network between the two machines and whether the peer's datanode process restarted.")),
    (r"NoRouteToHostException", Note("network", "A machine could not be reached over the network.",
                                     "Check that the target machine is up and reachable from this one.")),
    (r"SocketTimeoutException|millis timeout|PendingReplicationMonitor timed out",
     Note("timeout", "A peer did not respond in time, or a replication request was not completed in time.",
          "Check load and network latency on the peer, and whether replication is backed up.")),
    (r"Broken pipe|EOFException|stream is closed|Could not read from stream",
     Note("connection closed", "A transfer was cut off before it finished.",
          "Look at the sender: was it stopped, overloaded or restarted during the transfer?")),
    (r"Interrupt|Interruped|ClosedByInterrupt",
     Note("interrupted", "A transfer was cancelled while it was in progress.",
          "Check whether a task was killed or a pipeline was restarted around this time.")),
    (r"is valid, and cannot be written to|Adding an already existing block|Redundant addStoredBlock",
     Note("duplicate", "The same block was written or reported more than once.",
          "Check whether a retry or a replication request ran twice for this block.")),
    (r"does not belong to any file|BlockInfo not found in volumeMap",
     Note("orphan block", "A block is not part of any file, or a datanode is asked about a block it does not have.",
          "Check whether the file was deleted while the block was still being written, copied or removed.")),
    (r"Receiving empty packet|Reopen Block|Changing block file offset",
     Note("recovery path", "The block write is being resumed or looks unusual.",
          "Check the earlier part of the block's timeline for the failure that caused the retry.")),
    (r"Got exception while serving|Exception writing block|Failed to transfer|Exception in receiveBlock|"
     r"received exception|Exception java",
     Note("transfer failure", "A read, write or copy of a block failed.",
          "Read the exception text in the message and the lines just before it for the cause.")),
    (r"Exception|exception|Unexpected error", Note("other error", "An error was logged.",
                                                    "Read the full message and the events just before it.")),
    (r"Receiving block|allocateBlock|Received block|blockMap updated|PacketResponder .* terminating|"
     r"Served block|Transmitted block|Verification succeeded|ask .* to replicate|Starting thread to transfer|"
     r"Deleting block|invalidSet|Removing block .* neededReplications",
     Note("normal flow", "A usual step in writing, storing, serving, copying or deleting a block.",
          "Nothing to do on its own. Look at what is missing from, or extra in, the usual order.")),
]
COMPILED = [(re.compile(pattern), note) for pattern, note in RULES]


def lookup(template: str) -> Note:
    for pattern, note in COMPILED:
        if pattern.search(template):
            return note
    return Note(UNCLASSIFIED, "No note has been written for this kind of message.", "Read the message in the log.")
