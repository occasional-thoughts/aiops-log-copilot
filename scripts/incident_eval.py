"""Group the test-period alerts into incidents and measure what that does.

    python scripts/incident_eval.py     # needs scan_nodes.py and build_artifacts.py first
For each alert source (gradient boosting, the sequence model, and the true labels as a reference) the script reports
how many alerts become how many incidents, how often alerts inside incidents are true anomalies compared with
isolated alerts, and how well the incidents found from the model's alerts match the ones found from the labels.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from aiops import incidents, parse, sessions
from aiops.config import DATA, EVENTS, META, MODELS, REPORTS


def evaluate(name_of_part: str, s, scores, machines, all_pairs, config) -> dict:
    test = np.flatnonzero(scores["split"] == name_of_part) if name_of_part != "all" else np.arange(len(scores))
    pairs = all_pairs
    local = np.full(len(scores), -1)
    local[test] = np.arange(len(test))
    pairs = pairs[local[pairs["session"].to_numpy()] >= 0]
    session, machine = local[pairs["session"].to_numpy()], pairs["machine"].to_numpy()
    start = s.start[test]
    truth = scores["label"].to_numpy()[test].astype(bool)
    sources = {"gradient boosting": scores["lgbm"].to_numpy()[test] >= config["lgbm_cut"],
               "sequence model": scores["lstm"].to_numpy()[test] >= config["lstm_cut"], "true labels": truth}
    cells = {}
    out = {"sessions": int(len(test)), "window_minutes": incidents.WINDOW_S // 60, "min_alerts": incidents.MIN_ALERTS,
           "max_p": incidents.MAX_P}
    for name, alert in sources.items():
        found, isolated = incidents.find(session, machine, start, alert, len(machines))
        inside = np.concatenate([i.alerts for i in found]) if found else np.array([], dtype=int)
        cells[name] = {(i.machine, w) for i in found for w in range(i.first_window, i.last_window + 1)}
        mostly_true = sum(truth[i.alerts].mean() >= 0.5 for i in found)
        r = {"alerts": int(alert.sum()), "incidents": len(found), "isolated_alerts": int(len(isolated)),
             "alerts_in_incidents": int(len(inside)), "pages_after_grouping": len(found) + int(len(isolated)),
             "alert_precision_overall": float(truth[alert].mean()),
             "alert_precision_inside_incidents": float(truth[inside].mean()) if len(inside) else None,
             "alert_precision_isolated": float(truth[isolated].mean()) if len(isolated) else None,
             "incidents_mostly_true": int(mostly_true),
             "largest_incident_alerts": max((i.size for i in found), default=0),
             "median_incident_alerts": float(np.median([i.size for i in found])) if found else 0}
        out[name] = r
        print(f"{name:18s} {r['alerts']:5d} alerts -> {r['incidents']:3d} incidents ({r['alerts_in_incidents']} alerts) + "
              f"{r['isolated_alerts']} isolated; precision overall {r['alert_precision_overall']:.3f}, "
              f"inside incidents {r['alert_precision_inside_incidents']}, isolated {r['alert_precision_isolated']}")
    for name in ("gradient boosting", "sequence model"):
        a, b = cells[name], cells["true labels"]
        out[name]["incident_cells_agreeing_with_label_incidents"] = {"jaccard": len(a & b) / max(len(a | b), 1), "found": len(a), "from_labels": len(b)}
        print(f"{name}: incident cells overlap with those from the labels: jaccard {len(a & b) / max(len(a | b), 1):.2f} ({len(a)} vs {len(b)})")
    top = sorted(((i for i in incidents.find(session, machine, start, truth, len(machines))[0])), key=lambda i: -i.size)[:5]
    out["largest_incidents_from_labels"] = [{"machine": machines[i.machine], "alerts": i.size, "log10_p": i.log10_p,
                                              "minutes_from_test_start": [i.first_window * 15, (i.last_window + 1) * 15]} for i in top]
    return out


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    s = sessions.build(events, blocks, len(templates))
    scores = pd.read_parquet(DATA / "scores.parquet")
    machines = json.loads((DATA / "machines.json").read_text())
    pairs = pd.read_parquet(DATA / "nodes.parquet")
    config = json.loads((MODELS / "detector.json").read_text())
    result = {}
    for part in ("val", "test", "all"):
        print(f"\n== {part} ==")
        result[part] = evaluate(part, s, scores, machines, pairs, config)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "incident_eval.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
