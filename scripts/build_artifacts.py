"""Train the model the service uses, and score every session with it and with the sequence model.

    python scripts/build_artifacts.py     # needs scripts/run_sequence.py to have been run first
Writes models/lgbm.txt, models/detector.json, data/scores.parquet and reports/deployed.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from aiops import evaluate, models, parse, sequence, sessions
from aiops.config import DATA, EVENTS, META, MODELS, RAW, REPORTS, SPLIT


def main() -> None:
    events, blocks, templates = parse.load(EVENTS, META)
    k = len(templates)
    s = sessions.build(events, blocks, k)
    y = sessions.read_labels(RAW / "preprocessed" / "anomaly_label.csv", blocks)
    train, val, test = sessions.split_by_time(s.start, SPLIT)

    # The deployed gradient boosting model leaves out duration (see DECISIONS.md).
    x = {name: models.features(s, part, duration=False) for name, part in (("train", train), ("val", val), ("test", test))}
    booster = models.fit_lgbm(x["train"], y[train], x["val"], y[val])
    cut = evaluate.best_cut(y[val], booster.predict(x["val"]))
    MODELS.mkdir(exist_ok=True)
    booster.save_model(str(MODELS / "lgbm.txt"))
    deployed = {"gradient boosting (deployed, no duration)": evaluate.report(y[test], booster.predict(x["test"]), cut)}

    chosen = json.loads((REPORTS / "sequence.json").read_text())
    variant = chosen["chosen_on_validation"]
    lstm_cut = chosen["variants"][variant]["cut"]
    net = sequence.NextEvent(k)
    net.load_state_dict(torch.load(MODELS / "next_event_lstm.pt"))
    net.eval()
    lstm = np.zeros(len(s))
    everything = np.arange(len(s))
    for lo in range(0, len(s), 50_000):
        part = everything[lo:lo + 50_000]
        lstm[part] = sequence.scores(net, *sequence.encode(s, part, k))[variant]
    deployed[f"sequence model ({variant})"] = evaluate.report(y[test], lstm[test], lstm_cut)

    split = np.empty(len(s), dtype=object)
    for name, part in (("train", train), ("val", val), ("test", test)):
        split[part] = name
    scores = pd.DataFrame({"split": split, "label": y,
                           "lgbm": booster.predict(models.features(s, duration=False)), "lstm": lstm})
    scores.to_parquet(DATA / "scores.parquet", index=False)
    (MODELS / "detector.json").write_text(json.dumps({"lgbm_cut": cut, "lstm_variant": variant, "lstm_cut": lstm_cut,
                                                       "duration_feature": False}, indent=2))
    (REPORTS / "deployed.json").write_text(json.dumps(deployed, indent=2))
    for name, r in deployed.items():
        print(f"{name:45s} precision {r['precision']:.3f}  recall {r['recall']:.3f}  F1 {r['f1']:.3f}  "
              f"average precision {r['average_precision']:.3f}")


if __name__ == "__main__":
    main()
