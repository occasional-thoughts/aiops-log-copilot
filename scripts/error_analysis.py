"""Which anomalies does each model miss, which normal sessions does it flag, and what do those sessions look like?

    python scripts/error_analysis.py      # needs scripts/build_artifacts.py first
Test sessions only, using the cut-offs chosen on validation.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from aiops import parse, sessions
from aiops.config import EVENTS, META, MODELS, REPORTS
from aiops.detect import SCORES


def profile(counts: np.ndarray, rest: np.ndarray, templates: list[str], top: int = 4) -> list[dict]:
    """The message types that are most over-represented in `counts` compared with `rest` (share of sessions containing them)."""
    here, there = (counts > 0).mean(axis=0), (rest > 0).mean(axis=0)
    return [{"template": templates[j], "share_here": float(here[j]), "share_elsewhere": float(there[j])}
            for j in np.argsort(-(here - there))[:top] if here[j] > there[j]]


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    s = sessions.build(events, blocks, len(templates))
    scores = pd.read_parquet(SCORES)
    config = json.loads((MODELS / "detector.json").read_text())
    test = np.flatnonzero(scores["split"] == "test")
    y = scores["label"].to_numpy()[test]
    flagged = {"gradient boosting": scores["lgbm"].to_numpy()[test] >= config["lgbm_cut"],
               "sequence model": scores["lstm"].to_numpy()[test] >= config["lstm_cut"]}
    counts = s.counts[test]
    out = {"test_sessions": int(len(test)), "anomalies": int(y.sum())}

    both, only_gb, only_seq = (flagged["gradient boosting"] & flagged["sequence model"] & (y == 1),
                               flagged["gradient boosting"] & ~flagged["sequence model"] & (y == 1),
                               ~flagged["gradient boosting"] & flagged["sequence model"] & (y == 1))
    neither = (y == 1) & ~flagged["gradient boosting"] & ~flagged["sequence model"]
    out["anomalies_caught_by"] = {"both": int(both.sum()), "only gradient boosting": int(only_gb.sum()),
                                  "only sequence model": int(only_seq.sum()), "neither": int(neither.sum())}
    print(f"{int(y.sum())} anomalies in test. Caught by both {both.sum()}, only gradient boosting {only_gb.sum()}, "
          f"only sequence model {only_seq.sum()}, neither {neither.sum()}")

    for name, flag in flagged.items():
        missed, false_alarm = (y == 1) & ~flag, (y == 0) & flag
        caught = (y == 1) & flag
        r = {"missed": int(missed.sum()), "false_alarms": int(false_alarm.sum()), "caught": int(caught.sum())}
        if missed.sum():
            r["missed_look_like"] = profile(counts[missed], counts[caught] if caught.sum() else counts[y == 0], templates)
            r["missed_with_a_warning_or_error_line"] = float((s.problems[test][missed] > 0).mean())
        if false_alarm.sum():
            r["false_alarms_look_like"] = profile(counts[false_alarm], counts[(y == 0) & ~flag], templates)
        out[name] = r
        print(f"\n{name}: caught {r['caught']}, missed {r['missed']}, false alarms {r['false_alarms']}")
        for key in ("missed_look_like", "false_alarms_look_like"):
            for item in r.get(key, []):
                print(f"  {key.replace('_', ' ')}: {item['template'][:90]}  ({item['share_here']:.0%} of them vs {item['share_elsewhere']:.0%} of the rest)")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "error_analysis.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
