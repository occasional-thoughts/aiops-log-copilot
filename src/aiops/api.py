"""The web service.

    uvicorn aiops.api:app --app-dir src --port 8300
"""

from pathlib import Path
from typing import Literal

import os

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi import Path as UrlPath
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from fastapi.responses import PlainTextResponse

from aiops import assistant, obs, remediation
from aiops.detect import Detector

STATIC = Path(__file__).parent / "static"
BLOCK_PATTERN = r"^blk_-?\d{1,25}$"


class Decision(BaseModel):
    approve: bool
    who: str = Field(min_length=1, max_length=60)
    note: str = Field(default="", max_length=300)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    use_llm: bool = False          # let a local language model choose the tools (slower; rules are the default)


def create_app(detector=None, llm=assistant.hybrid_chooser, desk: remediation.Desk | None = None) -> FastAPI:
    app = FastAPI(title="AIOps log copilot", version="1.2.0")
    metrics = obs.Metrics()
    obs.install(app, metrics)
    state: dict = {}
    if desk is None:
        audit_path = os.environ.get("AIOPS_AUDIT")
        desk = remediation.Desk(approver_token=os.environ.get("AIOPS_APPROVER_TOKEN") or None,
                                log=remediation.AuditLog(Path(audit_path) if audit_path else None))

    def refuse(error: remediation.Refused):
        code = 403 if isinstance(error, remediation.Forbidden) else 404 if isinstance(error, remediation.Missing) else 409
        raise HTTPException(code, str(error))

    def det():
        if "detector" not in state:
            state["detector"] = detector or Detector.load()
        return state["detector"]

    @app.get("/api/health")
    def health():
        d = det()
        return {"status": "ok", "sessions": len(d.s), "threshold": d.config["lgbm_cut"]}

    @app.get("/api/blocks/{block}")
    def block_record(block: str = UrlPath(pattern=BLOCK_PATTERN)):
        record = det().record(block)
        if record is None:
            raise HTTPException(404, "no session for that block id")
        return record

    @app.get("/api/blocks/{block}/explain")
    def block_explain(block: str = UrlPath(pattern=BLOCK_PATTERN)):
        d = det()
        if not d.known(block):
            raise HTTPException(404, "no session for that block id")
        return {"reasons": d.reasons(block), "similar": d.similar(block), "timeline": d.timeline(block)}

    @app.get("/api/anomalies")
    def anomalies(n: int = Query(10, ge=1, le=50), split: Literal["train", "val", "test"] = "test"):
        return det().top_anomalies(n, split)

    @app.get("/api/incidents")
    def incidents(n: int = Query(10, ge=1, le=50)):
        return det().top_incidents(n)

    @app.get("/api/incidents/{incident_id}")
    def incident(incident_id: int = UrlPath(ge=1, le=100000)):
        found = det().incident(incident_id)
        if found is None:
            raise HTTPException(404, "no such incident")
        return {**found, "evidence": det().incident_evidence(incident_id)}

    @app.post("/api/incidents/{incident_id}/proposals", status_code=201)
    def propose(incident_id: int = UrlPath(ge=1, le=100000)):
        found = det().incident(incident_id)
        if found is None:
            raise HTTPException(404, "no such incident")
        return [p.public() for p in desk.propose(found, det().incident_evidence(incident_id))]

    @app.get("/api/proposals")
    def proposals():
        return [p.public() for p in desk.proposals.values()]

    @app.post("/api/proposals/{proposal_id}/decision")
    def decide(body: Decision, proposal_id: int = UrlPath(ge=1, le=1000000), x_approver_token: str | None = Header(default=None)):
        try:
            return desk.decide(proposal_id, body.approve, x_approver_token, body.who, body.note).public()
        except remediation.Refused as error:
            refuse(error)

    @app.post("/api/proposals/{proposal_id}/execute")
    def execute(proposal_id: int = UrlPath(ge=1, le=1000000), x_approver_token: str | None = Header(default=None)):
        try:
            return desk.execute(proposal_id, x_approver_token)
        except remediation.Refused as error:
            refuse(error)

    @app.get("/api/audit")
    def audit():
        return {"records": desk.log.records, "problems": desk.log.verify()}

    @app.get("/api/metrics", response_class=PlainTextResponse)
    def metrics_text():
        return metrics.render()

    @app.post("/api/ask")
    def ask(body: Question):
        result = assistant.Agent(det(), llm if body.use_llm else None).run(body.question)
        for step in result["trace"]:
            metrics.count("aiops_tool_calls_total", tool=step["tool"], outcome="error" if "error" in step else "ok")
        metrics.count("aiops_answers_total", grounded=str(result["grounded"]).lower(), chosen_by=result["chosen_by"].replace(" ", "_"))
        return result

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
