import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import remediation as r

INCIDENT = {"id": 3, "machine": "10.0.0.2"}
EVIDENCE = [{"template": "x reset by peer", "category": "network", "sessions": 40}]


def desk(token="secret"):
    return r.Desk(approver_token=token)


def test_a_network_incident_gets_network_proposals_with_the_machine_filled_in():
    d = desk()
    proposals = d.propose(INCIDENT, EVIDENCE)
    assert {p.category for p in proposals} == {"network"} and len(proposals) == 2
    assert "ping -c 5 10.0.0.2" in proposals[0].public()["action"]["command"]


def test_normal_flow_evidence_is_ignored_when_picking_the_category():
    d = desk()
    p = d.propose(INCIDENT, [{"template": "ok", "category": "normal flow", "sessions": 99}, {"template": "t", "category": "timeout", "sessions": 5}])
    assert p[0].category == "timeout"


def test_no_approval_without_the_right_token_or_with_approvals_off():
    d = desk()
    p = d.propose(INCIDENT, EVIDENCE)[0]
    with pytest.raises(r.Refused):
        d.decide(p.id, True, "wrong", "ana")
    with pytest.raises(r.Refused):
        d.decide(p.id, True, None, "ana")
    with pytest.raises(r.Refused):
        desk(token=None).decide(1, True, "secret", "ana")


def test_a_proposal_cannot_be_decided_twice_or_executed_before_approval():
    d = desk()
    p = d.propose(INCIDENT, EVIDENCE)[0]
    with pytest.raises(r.Refused):
        d.execute(p.id, "secret")
    d.decide(p.id, True, "secret", "ana")
    with pytest.raises(r.Refused):
        d.decide(p.id, False, "secret", "bob")
    assert d.execute(p.id, "secret")["dry_run"] is True
    with pytest.raises(r.Refused):
        d.execute(p.id, "secret")                                  # already executed


def test_medium_risk_needs_a_reason_and_a_rejected_proposal_cannot_run():
    d = desk()
    low, medium = d.propose(INCIDENT, EVIDENCE)
    assert low.action.risk == "low" and medium.action.risk == "medium"
    with pytest.raises(r.Refused):
        d.decide(medium.id, True, "secret", "ana")
    d.decide(medium.id, False, "secret", "ana")                    # rejecting needs no reason
    with pytest.raises(r.Refused):
        d.execute(medium.id, "secret")


def test_the_approver_must_give_a_name():
    d = desk()
    p = d.propose(INCIDENT, EVIDENCE)[0]
    with pytest.raises(r.Refused):
        d.decide(p.id, True, "secret", "  ")


def test_the_audit_chain_is_intact_and_detects_edits_and_deletions(tmp_path):
    d = r.Desk(approver_token="secret", log=r.AuditLog(tmp_path / "audit.jsonl"))
    p = d.propose(INCIDENT, EVIDENCE)[0]
    d.decide(p.id, True, "secret", "ana")
    d.execute(p.id, "secret")
    assert d.log.verify() == [] and len(d.log.records) == 4
    assert r.AuditLog(tmp_path / "audit.jsonl").verify() == []     # survives a reload from disk
    d.log.records[2]["by"] = "mallory"
    assert d.log.verify()
    d.log.records[2]["by"] = "ana"
    del d.log.records[1]
    assert d.log.verify()


def test_commands_are_text_only_nothing_is_run():
    import subprocess
    import unittest.mock as mock

    d = desk()
    p = d.propose(INCIDENT, EVIDENCE)[0]
    d.decide(p.id, True, "secret", "ana")
    with mock.patch.object(subprocess, "run") as run, mock.patch("os.system") as system:
        d.execute(p.id, "secret")
    assert not run.called and not system.called
