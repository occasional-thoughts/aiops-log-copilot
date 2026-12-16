"""Remediation proposals with a human approval gate and an audit trail. Nothing here changes any system.

An incident (a burst of alerts on one machine) gets a proposed action chosen from a fixed catalog by the kind of
message that dominates the incident's sessions. The proposal states its evidence, its risk and whether it can be
undone. A person with the approver token approves or rejects it. An approved proposal can be "executed", which only
records what would have been run (dry run) and returns the exact command text. The catalog contains commands as
text for a person to review, and the code never runs them.

Every step is appended to a log whose records are chained by hash, so editing or deleting an earlier record is
detected when the chain is verified.
"""

import hashlib
import hmac
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROPOSED, APPROVED, REJECTED, EXECUTED = "proposed", "approved", "rejected", "executed (dry run)"


@dataclass(frozen=True)
class Action:
    name: str
    command: str          # text only, never run
    risk: str             # low, medium, high
    reversible: bool
    why: str


CATALOG: dict[str, list[Action]] = {
    "network": [Action("check network path", "ping -c 5 {machine} && traceroute {machine}", "low", True, "A reset or unreachable peer points at the network path or the peer's process."),
                Action("restart datanode service", "ssh {machine} 'sudo systemctl restart hadoop-datanode'", "medium", True, "A datanode process that stopped answering is cleared by a restart; blocks it holds are re-reported.")],
    "timeout": [Action("check load on the machine", "ssh {machine} 'uptime; iostat -x 1 3'", "low", True, "Timeouts follow an overloaded disk or network on the peer."),
                Action("lower replication traffic", "hdfs dfsadmin -setBalancerBandwidth 10485760", "medium", True, "Replication competing with writes can starve the channel.")],
    "connection closed": [Action("check the sending side", "ssh {machine} 'tail -n 200 /var/log/hadoop/datanode.log'", "low", True, "A stream cut short usually shows its cause on the sender.")],
    "interrupted": [Action("look for cancelled tasks", "yarn application -list -appStates KILLED", "low", True, "Interrupted transfers follow killed or restarted tasks.")],
    "duplicate": [Action("check for repeated replication requests", "hdfs fsck / -blocks -locations | head -n 50", "low", True, "Duplicates come from a retry or a replication request issued twice.")],
    "orphan block": [Action("find files whose blocks are missing", "hdfs fsck / -list-corruptfileblocks", "low", True, "Blocks tied to no file are left over from deleted or half-written files.")],
    "recovery path": [Action("inspect the earlier part of the block's timeline", "ssh {machine} 'grep {block} /var/log/hadoop/datanode.log'", "low", True, "A resumed write follows an earlier failure.")],
    "transfer failure": [Action("check the disk on the machine", "ssh {machine} 'df -h; dmesg | tail -n 50'", "low", True, "Failed reads and writes often follow a full or failing disk.")],
    "other error": [Action("read the full error text", "ssh {machine} 'grep -i exception /var/log/hadoop/datanode.log | tail -n 50'", "low", True, "Unclassified errors need a person to read them.")],
}


@dataclass
class Proposal:
    id: int
    incident: int
    machine: str
    category: str
    action: Action
    evidence: list[dict]
    status: str = PROPOSED
    decided_by: str | None = None
    note: str = ""

    def public(self) -> dict:
        d = asdict(self)
        d["action"]["command"] = self.action.command.format(machine=self.machine, block="<block id>")
        return d


class AuditLog:
    """Append-only records chained by SHA-256, one JSON object per line."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.records: list[dict] = []
        if path and path.exists():
            self.records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    @staticmethod
    def _hash(previous: str, body: dict) -> str:
        return hashlib.sha256((previous + json.dumps(body, sort_keys=True)).encode()).hexdigest()

    def add(self, event: str, **data) -> dict:
        body = {"n": len(self.records), "time": time.time(), "event": event, **data}
        previous = self.records[-1]["hash"] if self.records else ""
        record = {**body, "prev": previous, "hash": self._hash(previous, body)}
        self.records.append(record)
        if self.path:
            with open(self.path, "a") as handle:
                handle.write(json.dumps(record) + "\n")
        return record

    def verify(self) -> list[str]:
        """Problems found in the chain (empty means intact)."""
        problems, previous = [], ""
        for i, record in enumerate(self.records):
            body = {k: v for k, v in record.items() if k not in ("prev", "hash")}
            if record["prev"] != previous or record["hash"] != self._hash(previous, body) or record["n"] != i:
                problems.append(f"record {i} does not match the chain")
            previous = record["hash"]
        return problems


class Refused(Exception):
    """A rule was broken. The subclasses say which kind, so a service can answer with the right status."""


class Forbidden(Refused):
    pass


class Conflict(Refused):
    pass


class Missing(Refused):
    pass


@dataclass
class Desk:
    """Holds proposals and enforces the rules about who may do what and in which order."""
    approver_token: str | None = None            # None means approvals are switched off
    log: AuditLog = field(default_factory=AuditLog)
    proposals: dict = field(default_factory=dict)

    def propose(self, incident: dict, evidence: list[dict]) -> list[Proposal]:
        """One proposal per catalog action for the dominant error category of the incident."""
        categories = [e for e in evidence if e["category"] != "normal flow"]
        category = categories[0]["category"] if categories else "other error"
        out = []
        for action in CATALOG.get(category, CATALOG["other error"]):
            p = Proposal(len(self.proposals) + 1, incident["id"], incident["machine"], category, action, evidence[:3])
            self.proposals[p.id] = p
            self.log.add("proposed", proposal=p.id, incident=p.incident, machine=p.machine, action=action.name, risk=action.risk)
            out.append(p)
        return out

    def _authorised(self, token: str | None) -> None:
        if not self.approver_token:
            raise Forbidden("approvals are switched off: no approver token is configured")
        if token is None or not hmac.compare_digest(token.encode(), self.approver_token.encode()):
            raise Forbidden("approver token missing or wrong")

    def _get(self, proposal_id: int) -> Proposal:
        if proposal_id not in self.proposals:
            raise Missing("no such proposal")
        return self.proposals[proposal_id]

    def decide(self, proposal_id: int, approve: bool, token: str | None, who: str, note: str = "") -> Proposal:
        self._authorised(token)
        p = self._get(proposal_id)
        if p.status != PROPOSED:
            raise Conflict(f"proposal is already {p.status}")
        if not who.strip():
            raise Conflict("an approver name is required")
        if approve and p.action.risk != "low" and not note.strip():
            raise Conflict("a medium or high risk action needs a reason")
        p.status, p.decided_by, p.note = (APPROVED if approve else REJECTED), who.strip(), note.strip()
        self.log.add("approved" if approve else "rejected", proposal=p.id, by=p.decided_by, note=p.note)
        return p

    def execute(self, proposal_id: int, token: str | None) -> dict:
        """Dry run only: records and returns what would be run."""
        self._authorised(token)
        p = self._get(proposal_id)
        if p.status != APPROVED:
            raise Conflict(f"only an approved proposal can be executed (this one is {p.status})")
        command = p.action.command.format(machine=p.machine, block="<block id>")
        p.status = EXECUTED
        self.log.add("executed (dry run)", proposal=p.id, command=command, by=p.decided_by)
        return {"proposal": p.id, "dry_run": True, "would_run": command, "reversible": p.action.reversible}
