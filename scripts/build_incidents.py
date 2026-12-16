"""Group the deployed model's alerts into incidents over the whole log and save them for the service.

    python scripts/build_incidents.py     # needs scan_nodes.py and build_artifacts.py first
Writes data/incidents.json (incidents and a per-machine summary).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from aiops import incidents, parse, sessions
from aiops.config import DATA, EVENTS, META, MODELS


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    s = sessions.build(events, blocks, len(templates))
    scores = pd.read_parquet(DATA / "scores.parquet")
    machines = json.loads((DATA / "machines.json").read_text())
    pairs = pd.read_parquet(DATA / "nodes.parquet")
    config = json.loads((MODELS / "detector.json").read_text())
    alert = scores["lgbm"].to_numpy() >= config["lgbm_cut"]
    found, isolated = incidents.find(pairs["session"].to_numpy(), pairs["machine"].to_numpy(), s.start, alert, len(machines))
    t0 = float(s.start.min())
    out = []
    for n, inc in enumerate(sorted(found, key=lambda i: -i.size), 1):
        out.append({"id": n, "machine": machines[inc.machine], "alerts": inc.size, "log10_p": inc.log10_p,
                    "start_s": t0 + inc.first_window * incidents.WINDOW_S, "end_s": t0 + (inc.last_window + 1) * incidents.WINDOW_S,
                    "sessions": [blocks[i] for i in inc.alerts[:200]], "members": [int(i) for i in inc.alerts]})
    per_machine = {}
    touched = np.bincount(pairs["machine"], minlength=len(machines))
    flagged = np.bincount(pairs["machine"], weights=alert[pairs["session"].to_numpy()], minlength=len(machines))
    for m, name in enumerate(machines):
        per_machine[name] = {"sessions": int(touched[m]), "alerts": int(flagged[m])}
    (DATA / "incidents.json").write_text(json.dumps({"base_alert_rate": float(alert.mean()), "t0": t0, "incidents": out,
                                                     "isolated": int(len(isolated)), "machines": per_machine}))
    print(f"{int(alert.sum()):,} alerts -> {len(out)} incidents holding {sum(i['alerts'] for i in out):,}; {len(isolated):,} isolated")


if __name__ == "__main__":
    main()
