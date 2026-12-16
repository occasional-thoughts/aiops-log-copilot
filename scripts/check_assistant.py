"""Measure the assistant and its explanations on real test sessions.

    python scripts/check_assistant.py
1. Explanations: for flagged true anomalies, is the top reason a message that is really in the session, and is it a message
   type that is more common in anomalous than in normal training sessions?
2. The assistant on real blocks with rules and, if a local language model is running, with it.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aiops import assistant
from aiops.config import REPORTS
from aiops.detect import Detector

SAMPLE = 300


def main() -> None:
    d = Detector.load()
    scores = d.scores
    rng = np.random.default_rng(42)
    test = scores["split"] == "test"
    train = scores["split"] == "train"
    caught = np.flatnonzero(test & (scores["label"] == 1) & (scores["lgbm"] >= d.config["lgbm_cut"]))
    pick = rng.choice(caught, size=min(SAMPLE, len(caught)), replace=False)

    train_counts = d.s.counts[np.flatnonzero(train)]
    y_train = scores["label"].to_numpy()[np.flatnonzero(train)]
    anomalous_share = (train_counts[y_train == 1] > 0).mean(axis=0)
    normal_share = (train_counts[y_train == 0] > 0).mean(axis=0)

    missing = present = distinguishing = with_template = 0
    categories: dict[str, int] = {}
    for i in pick:
        top = d.reasons(d.s.blocks[i], top=1)
        if not top or top[0].get("template") is None:
            continue
        with_template += 1
        j = int(top[0]["feature"].split("_")[1])
        value = top[0]["value"]
        if value == 0:          # the reason is a missing message: it should be one that normal sessions usually have
            missing += 1
            distinguishing += int(normal_share[j] - anomalous_share[j] >= 0.2)
        else:                   # the reason is a message that is there: it should be more common in anomalies
            present += 1
            distinguishing += int(anomalous_share[j] - normal_share[j] >= 0.2)
        categories[top[0]["category"]] = categories.get(top[0]["category"], 0) + 1
    explanations = {"sampled_true_anomalies": int(len(pick)), "top_reason_is_a_message": with_template,
                    "top_reason_is_a_message_that_is_present": present, "top_reason_is_a_message_that_is_missing": missing,
                    "top_reason_agrees_with_training_data": distinguishing,
                    "top_reason_categories": categories}
    print(json.dumps(explanations, indent=2))

    blocks = [d.s.blocks[i] for i in pick[:5]]
    questions = [f"Why was {b} flagged?" for b in blocks] + ["Which are the most suspicious blocks?", "show me the worst anomalies",
                                                             "what is the weather today", "Why was blk_000 flagged?"]
    runs = {}
    for name, chooser in (("rules", None), ("language model", assistant.llm_chooser)):
        rows = []
        for q in questions:
            start = time.time()
            r = assistant.Agent(d, chooser).run(q)
            rows.append({"question": q, "chosen_by": r["chosen_by"], "tools": [s["tool"] for s in r["trace"]],
                         "errors": [s["error"] for s in r["trace"] if "error" in s], "seconds": round(time.time() - start, 1)})
        runs[name] = rows
        print(f"\n{name}:")
        for row in rows:
            print(f"  {row['chosen_by']:15s} {','.join(row['tools']) or '-':40s} {row['errors'] or ''} {row['seconds']}s  | {row['question']}")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "assistant_check.json").write_text(json.dumps({"explanations": explanations, "assistant": runs}, indent=2))


if __name__ == "__main__":
    main()
