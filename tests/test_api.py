import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aiops import api, assistant, remediation
from test_assistant import Stub


class Served(Stub):
    s = np.zeros(3)
    config = {"lgbm_cut": 0.5}

    def known(self, block):
        return block in ("blk_1", "blk_-2")

    def record(self, block):
        return super().record(block) if self.known(block) else None

    def incident(self, incident_id):
        return {"id": 3, "machine": "10.0.0.2", "alerts": 41, "log10_p": -40.0, "start_s": 0, "end_s": 1800} if incident_id == 3 else None

    def incident_evidence(self, incident_id, top=5):
        return [{"template": "x reset by peer", "category": "network", "sessions": 40, "of": 41}]


@pytest.fixture
def client():
    return TestClient(api.create_app(Served(), llm=assistant.rule_chooser, desk=remediation.Desk(approver_token="secret")))


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_a_block_is_scored_and_explained(client):
    assert client.get("/api/blocks/blk_1").json()["flagged"] is True
    body = client.get("/api/blocks/blk_-2/explain").json()
    assert body["reasons"] and body["similar"] and body["timeline"]


def test_unknown_block_is_404(client):
    assert client.get("/api/blocks/blk_555").status_code == 404
    assert client.get("/api/blocks/blk_555/explain").status_code == 404


@pytest.mark.parametrize("path", ["/api/blocks/notablock", "/api/blocks/blk_1;drop", "/api/anomalies?n=0", "/api/anomalies?n=500",
                                  "/api/anomalies?split=other"])
def test_bad_input_is_refused(client, path):
    assert client.get(path).status_code == 422


def test_anomalies_listed(client):
    assert client.get("/api/anomalies?n=3").json()[0]["block"] == "blk_9"


def test_ask_uses_the_tools_and_reports_which_chose_them(client):
    body = client.post("/api/ask", json={"question": "Why was blk_1 flagged?"}).json()
    assert body["chosen_by"] == "rules" and "blk_1: flagged" in body["answer"]
    asked = client.post("/api/ask", json={"question": "Why was blk_1 flagged?", "use_llm": True}).json()
    assert asked["chosen_by"] == "language model" and asked["grounded"]                 # the stand-in chooser was used when asked for
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 422          # too short
    assert client.post("/api/ask", json={"question": "x" * 301}).status_code == 422     # too long


TOKEN = {"X-Approver-Token": "secret"}


def test_incidents_are_listed_and_described(client):
    assert client.get("/api/incidents").json()[0]["machine"] == "10.0.0.2"
    body = client.get("/api/incidents/3").json()
    assert body["evidence"][0]["category"] == "network"
    assert client.get("/api/incidents/99").status_code == 404 and client.get("/api/incidents/0").status_code == 422


def test_proposal_lifecycle_over_http(client):
    made = client.post("/api/incidents/3/proposals")
    assert made.status_code == 201 and len(made.json()) == 2
    low = next(p for p in made.json() if p["action"]["risk"] == "low")
    assert "ping -c 5 10.0.0.2" in low["action"]["command"]
    assert client.post(f"/api/proposals/{low['id']}/execute", headers=TOKEN).status_code == 409          # not approved yet
    decided = client.post(f"/api/proposals/{low['id']}/decision", json={"approve": True, "who": "ana"}, headers=TOKEN)
    assert decided.status_code == 200 and decided.json()["status"] == "approved"
    done = client.post(f"/api/proposals/{low['id']}/execute", headers=TOKEN).json()
    assert done["dry_run"] is True and "ping" in done["would_run"]
    audit = client.get("/api/audit").json()
    assert audit["problems"] == [] and [r["event"] for r in audit["records"]][-2:] == ["approved", "executed (dry run)"]


def test_approvals_need_the_token_and_the_rules(client):
    made = client.post("/api/incidents/3/proposals").json()
    medium = next(p for p in made if p["action"]["risk"] == "medium")
    body = {"approve": True, "who": "ana"}
    assert client.post(f"/api/proposals/{medium['id']}/decision", json=body).status_code == 403
    assert client.post(f"/api/proposals/{medium['id']}/decision", json=body, headers={"X-Approver-Token": "nope"}).status_code == 403
    assert client.post(f"/api/proposals/{medium['id']}/decision", json=body, headers=TOKEN).status_code == 409   # needs a reason
    assert client.post(f"/api/proposals/{medium['id']}/decision", json={**body, "note": "peer is hung"}, headers=TOKEN).status_code == 200
    assert client.post(f"/api/proposals/{medium['id']}/decision", json=body, headers=TOKEN).status_code == 409   # already decided
    assert client.post("/api/proposals/999/decision", json=body, headers=TOKEN).status_code == 404


def test_approvals_are_off_without_a_configured_token():
    app = TestClient(api.create_app(Served(), llm=assistant.rule_chooser, desk=remediation.Desk(approver_token=None)))
    made = app.post("/api/incidents/3/proposals").json()
    r = app.post(f"/api/proposals/{made[0]['id']}/decision", json={"approve": True, "who": "ana"}, headers={"X-Approver-Token": ""})
    assert r.status_code == 403 and "switched off" in r.json()["detail"]


def test_decision_body_is_validated(client):
    made = client.post("/api/incidents/3/proposals").json()
    url = f"/api/proposals/{made[0]['id']}/decision"
    assert client.post(url, json={"approve": True, "who": ""}, headers=TOKEN).status_code == 422
    assert client.post(url, json={"approve": "maybe", "who": "ana"}, headers=TOKEN).status_code == 422
    assert client.post(url, json={"approve": True, "who": "a" * 61}, headers=TOKEN).status_code == 422


def test_every_response_has_a_request_id_and_metrics_count_it(client):
    r = client.get("/api/blocks/blk_1")
    assert len(r.headers["X-Request-ID"]) == 12
    client.get("/api/blocks/blk_-2")
    client.get("/api/blocks/not-a-block")
    client.post("/api/ask", json={"question": "Why was blk_1 flagged?"})
    text = client.get("/api/metrics").text
    assert 'aiops_requests_total{route="/api/blocks/{block}",status="200"} 2' in text
    assert 'aiops_requests_total{route="/api/blocks/{block}",status="422"} 1' in text
    assert 'aiops_tool_calls_total{outcome="ok",tool="get_record"} 1' in text
    assert 'aiops_answers_total{chosen_by="rules",grounded="true"} 1' in text
    assert 'aiops_request_seconds_count{route="/api/ask"} 1' in text
    assert "blk_" not in text                          # raw block ids never become label values


def test_each_request_writes_one_json_log_line(client, caplog):
    import json
    import logging

    with caplog.at_level(logging.INFO, logger="aiops.request"):
        client.get("/api/health")
    lines = [json.loads(r.message) for r in caplog.records if r.name == "aiops.request"]
    assert lines and lines[-1]["route"] == "/api/health" and lines[-1]["status"] == 200 and lines[-1]["ms"] >= 0
