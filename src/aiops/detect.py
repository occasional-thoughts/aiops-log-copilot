"""The detector: scored sessions, plus the lookups the assistant and the API need.

It holds the trained gradient boosting model, the precomputed scores of every session (built by
scripts/build_artifacts.py), and the sessions themselves for timelines and similar-incident search.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from aiops import explain, models, parse, runbook, sessions
from aiops.config import DATA, EVENTS, META, MODELS, RAW

SCORES = DATA / "scores.parquet"
NODES = DATA / "nodes.parquet"
MACHINES = DATA / "machines.json"
INCIDENTS = DATA / "incidents.json"
DETECTOR = MODELS / "detector.json"
LGBM = MODELS / "lgbm.txt"


class Detector:
    def __init__(self, s: sessions.Sessions, templates: list[str], booster, scores: pd.DataFrame, config: dict,
                 nodes: pd.DataFrame | None = None, machines: list[str] | None = None, incident_data: dict | None = None):
        self.s, self.templates, self.booster, self.scores, self.config = s, templates, booster, scores, config
        self.machines = machines or []
        self.machine_index = {m: i for i, m in enumerate(self.machines)}
        self.incident_data = incident_data or {"incidents": [], "machines": {}, "base_alert_rate": 0.0, "isolated": 0}
        self.by_session: dict[int, list[int]] = {}
        if nodes is not None:
            for sess, mach in zip(nodes["session"].to_numpy(), nodes["machine"].to_numpy()):
                self.by_session.setdefault(int(sess), []).append(int(mach))
        self.member_of = {m: inc for inc in self.incident_data["incidents"] for m in inc["members"]}
        self.index = {name: i for i, name in enumerate(s.blocks)}
        # Past incidents to compare with: the anomalous training sessions, as unit-length count vectors.
        pool = np.flatnonzero((scores["split"] == "train") & (scores["label"] == 1))
        counts = s.counts[pool]
        self.pool = pool
        self.pool_unit = counts / np.maximum(np.linalg.norm(counts, axis=1, keepdims=True), 1e-9)

    @classmethod
    def load(cls) -> "Detector":
        events, blocks, templates = parse.load(EVENTS, META)
        s = sessions.build(events, blocks, len(templates))
        extra = {}
        if NODES.exists() and MACHINES.exists() and INCIDENTS.exists():
            extra = {"nodes": pd.read_parquet(NODES), "machines": json.loads(MACHINES.read_text()),
                     "incident_data": json.loads(INCIDENTS.read_text())}
        return cls(s, templates, lgb.Booster(model_file=str(LGBM)), pd.read_parquet(SCORES),
                   json.loads(DETECTOR.read_text()), **extra)

    def known(self, block: str) -> bool:
        return block in self.index

    def record(self, block: str) -> dict | None:
        i = self.index.get(block)
        if i is None:
            return None
        row = self.scores.iloc[i]
        return {"block": block, "split": row["split"], "events": int(self.s.counts[i].sum()),
                "duration_s": float(self.s.end[i] - self.s.start[i]), "warnings_or_errors": int(self.s.problems[i]),
                "probability": float(row["lgbm"]), "flagged": bool(row["lgbm"] >= self.config["lgbm_cut"]),
                "sequence_surprise": float(row["lstm"]), "sequence_flagged": bool(row["lstm"] >= self.config["lstm_cut"]),
                "dataset_label": "anomaly" if row["label"] == 1 else "normal"}

    def timeline(self, block: str, limit: int = 25) -> list[dict] | None:
        i = self.index.get(block)
        if i is None:
            return None
        return [{"at_s": at, "template": self.templates[e], "category": runbook.lookup(self.templates[e]).category}
                for at, e in self.s.timeline(i)[:limit]]

    def reasons(self, block: str, top: int = 5) -> list[dict] | None:
        i = self.index.get(block)
        if i is None:
            return None
        row = models.features(self.s, np.array([i]), duration=False)
        out = explain.top_reasons(self.booster, row, self.templates, top)
        for reason in out:
            if reason["template"] is not None:
                note = runbook.lookup(reason["template"])
                reason |= {"category": note.category, "meaning": note.meaning, "check": note.check}
        return out

    def similar(self, block: str, k: int = 3) -> list[dict] | None:
        i = self.index.get(block)
        if i is None:
            return None
        vector = self.s.counts[i]
        vector = vector / max(float(np.linalg.norm(vector)), 1e-9)
        similarity = self.pool_unit @ vector
        out = []
        for j in np.argsort(-similarity):
            if self.pool[j] != i:
                out.append({"block": self.s.blocks[self.pool[j]], "similarity": float(similarity[j])})
            if len(out) == k:
                break
        return out

    def top_anomalies(self, n: int = 10, split: str = "test") -> list[dict]:
        part = self.scores[self.scores["split"] == split].nlargest(n, "lgbm")
        return [{"block": self.s.blocks[i], "probability": float(p)} for i, p in zip(part.index, part["lgbm"])]

    # --- machines and incidents -------------------------------------------------------------------------

    def known_machine(self, machine: str) -> bool:
        return machine in self.machine_index

    def machines_of(self, block: str) -> list[str] | None:
        i = self.index.get(block)
        return None if i is None else [self.machines[m] for m in self.by_session.get(i, [])]

    def incident_of(self, block: str) -> dict | None:
        """The incident this block's alert belongs to, or a note that it is isolated or not an alert."""
        i = self.index.get(block)
        if i is None:
            return None
        inc = self.member_of.get(i)
        if inc is None:
            alerted = bool(self.scores.iloc[i]["lgbm"] >= self.config["lgbm_cut"])
            return {"in_incident": False, "alerted": alerted}
        return {"in_incident": True, "alerted": True, "id": inc["id"], "machine": inc["machine"], "alerts": inc["alerts"],
                "minutes": round((inc["end_s"] - inc["start_s"]) / 60), "log10_p": inc["log10_p"]}

    def machine_report(self, machine: str) -> dict | None:
        row = self.incident_data["machines"].get(machine)
        if row is None:
            return None
        base = self.incident_data["base_alert_rate"]
        rate = row["alerts"] / max(row["sessions"], 1)
        mine = [i for i in self.incident_data["incidents"] if i["machine"] == machine]
        return {"machine": machine, "sessions": row["sessions"], "alerts": row["alerts"], "alert_rate": rate,
                "lift": rate / base if base else None, "incident_count": len(mine), "incidents": [{"id": i["id"], "alerts": i["alerts"]} for i in mine]}

    def top_machines(self, n: int = 5, min_sessions: int = 300) -> list[dict]:
        base = self.incident_data["base_alert_rate"]
        rows = [self.machine_report(m) for m, v in self.incident_data["machines"].items() if v["sessions"] >= min_sessions]
        rows = [r for r in rows if r]
        return sorted(rows, key=lambda r: -r["lift"])[:n] if base else []

    def top_incidents(self, n: int = 5) -> list[dict]:
        return [{"id": i["id"], "machine": i["machine"], "alerts": i["alerts"], "minutes": round((i["end_s"] - i["start_s"]) / 60),
                 "log10_p": i["log10_p"]} for i in self.incident_data["incidents"][:n]]

    def incident(self, incident_id: int) -> dict | None:
        for inc in self.incident_data["incidents"]:
            if inc["id"] == incident_id:
                return {k: inc[k] for k in ("id", "machine", "alerts", "log10_p", "start_s", "end_s")}
        return None

    def incident_evidence(self, incident_id: int, top: int = 5) -> list[dict]:
        """The message types most often present in the incident's alerted sessions, with their runbook category."""
        inc = next((i for i in self.incident_data["incidents"] if i["id"] == incident_id), None)
        if inc is None:
            return []
        members = np.array(inc["members"])
        present = (self.s.counts[members] > 0).sum(axis=0)
        out = []
        for j in np.argsort(-present)[: top + 12]:
            note = runbook.lookup(self.templates[j])
            out.append({"template": self.templates[j], "category": note.category, "sessions": int(present[j]), "of": int(len(members))})
        errors = [e for e in out if e["category"] != "normal flow"]
        return (errors + [e for e in out if e["category"] == "normal flow"])[:top]

    def search_runbook(self, query: str, k: int = 3) -> list[dict]:
        if not hasattr(self, "_retriever"):
            from aiops import retrieval
            self._retriever = retrieval.Retriever(retrieval.documents(self.templates))
        results = self._retriever.search(query, k, method="hybrid" if self._retriever.vectors is not None else "tfidf")
        out = []
        for r in results:
            template = self.templates[r["doc"]]
            note = runbook.lookup(template)
            out.append({"template": template, "category": note.category, "meaning": note.meaning, "check": note.check})
        return out
