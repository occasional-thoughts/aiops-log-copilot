# Progress

Each item is done only when its check has passed. Numbers come from `reports/*.json`.

## Phase 1: data and baselines (days 1 to 2)
- [x] Parse the HDFS log into events and templates (`parse.py`, `scripts/prepare.py`); 575,061 blocks, 54 templates
- [x] Sessions, labels, split by time (`sessions.py`)
- [x] Scoring for rare anomalies (`evaluate.py`), exact cut-off search on validation
- [x] Keyword rule, isolation forest, gradient boosting scored on the test set (`reports/baselines.json`)
- [x] Tests for all of the above

## Phase 2: sequence model and drift (day 3)
- [x] Train the next-event LSTM on normal sessions and score it (`scripts/run_sequence.py`, `reports/sequence.json`)
- [x] Rerun baselines with the isolation forest without the duration feature, and record whether the flagged share stabilises
- [x] Update the README results table and limitations

## Phase 3: error analysis and explanations (day 4)
- [x] List which anomalies each model misses and which normal sessions it wrongly flags (`scripts/error_analysis.py`)
- [x] Explain a session from the gradient boosting model with TreeSHAP contributions (`explain.py`), checked: contributions add up to the model output
- [x] Record what the explanations show and do not show

## Phase 4: root-cause assistant (days 5 to 6)
- [x] Runbook: a short, handwritten note for each message template (`runbook.py`), checked: every template has an entry
- [x] Tools: session timeline, top contributing events, similar past incidents, runbook lookup (in `detect.py` and `assistant.py`)
- [x] Assistant loop with a local language model when available, and a deterministic fallback (`assistant.py`)
- [x] Checks on fixed cases: answers use only tool output, unknown blocks are refused, text inside a log line cannot give the assistant instructions (`tests/test_assistant.py`)
- [x] Measure on a sample of real test anomalies: does the top reason shown match the events that distinguish the session

## Phase 5: service and packaging (day 7)
- [x] FastAPI service: health, score a block, list top anomalies, explain, ask (`api.py`)
- [x] API tests including bad input
- [x] Dockerfile written; built and run (16 Dec 2026, approved by the user); health, incidents, ask, approval gate, audit checked

## Phase 6: write-up and rehearsal (days 8 to 10)
- [x] README: final results, design choices, limits, run commands
- [x] Study guide `docs/how-it-works.md` with a demo script and interview questions
- [x] Full test run (36 passed), and update the project note in memory

# Round 2: depth for the role (16 Dec 2026)
Goal: close the gaps found in the rating (inflated supervised score, one split, thin agent, no node-level reasoning, no streaming, no second dataset, no CI). Nothing here needs a download except the last phase.

## Phase 7: stronger evaluation
- [x] Label-leak ablation: drop the message types the labels depend on, retrain, show how far each model falls (`scripts/ablation.py`)
- [x] Bootstrap confidence intervals on every test metric (`evaluate.py`, `reports/intervals.json`)
- [x] Rolling-origin evaluation: several train/validate/test windows, not one (`scripts/rolling.py`)
- [x] Alert-budget view: alerts per hour, precision at k, cost-based cut-off (`reports/alert_budget.json`)

## Phase 8: node-level root cause and incident correlation
- [x] Extract datanode addresses per session (`nodes.py`), tested on a made-up log
- [x] Per-node anomaly lift against a permutation null (`scripts/node_rca.py`), reported with its limits (no ground truth for faulty nodes)
- [x] Group alerts into incidents by time and node, report the alert reduction (`incidents.py`, `scripts/incident_eval.py`)
- [x] Assistant tools: `node_report`, `incident_summary`; tests

## Phase 9: streaming and early detection
- [x] Online detector that takes log lines one at a time and raises alerts while a session is still open (`stream.py`), tested
- [x] Early-detection measurement: share of a session seen, and seconds elapsed, when the alert fires (`scripts/early_detection.py`)
- [x] Drift monitor (population stability index on message mix, flagged rate) with a retrain trigger, replayed over the log (`drift.py`)

## Phase 10: log parsing
- [x] Drain-style template miner written from scratch (`drain.py`), tested
- [x] Grouping accuracy against the dataset's own 29 templates, compared with the mask-based parser (`scripts/parser_eval.py`)
- [x] Open-world handling: a message type never seen in training is flagged as novel instead of crashing or being ignored; tested

## Phase 11: agent depth
- [x] Runbook retrieval with local embeddings (`bge-m3`), measured: does the right note come back (`retrieval.py`)
- [x] Remediation proposals with an approval gate and an audit log, dry run only, never executed (`remediation.py`)
- [x] Agent evaluation suite: 55 cases (rules 47, model every step 48, model intent only 52, rules then model 53) (tool choice, grounding of every number and id, refusals, injection, multi-block), scored automatically (`evals/`, `reports/agent_eval.json`)
- [x] Grounding verifier: every block id and number in an answer must appear in tool results; tested with bad answers

## Phase 12: engineering
- [x] CI workflow file, Makefile, structured request logging and `/api/metrics` with tests
- [x] Final README and study guide updated with round-2 results (memory note below)
- [x] Second dataset (BGL) through the same pipeline (approved download; results weak for the unsupervised models, see README)
- [x] Docker build and run

- [x] Pushed to a private GitHub repo (16 Dec 2026, approved); CI green: 104 passed, 1 skipped

- [x] Failure fixes (16 Dec 2026): BGL LSTM truncation bug fixed (F1 0.17 to 0.25, still weak); self-adjusting cut-off tried and not adopted (held-out origins show no gain); isolation forest on a 12-hour training window helps unevenly (mean F1 0.54 to 0.63). 111 tests.

## Phase 13: fixes from the literature (16 Dec 2026)
- [x] Read Le and Zhang (ICSE 2022) and LogRobust (FSE 2019) against this project's BGL results
- [x] Word-count features for BGL (`bgl.read_words`, `scripts/bgl_semantic.py`): gradient boosting F1 0.692 to 0.893 on the standard split; better at 6 of 7 rolling origins, worse at 1 (`scripts/bgl_semantic_rolling.py`)
- [x] Isolation forest with the same features: no benefit, reported
- [x] Test for the word reader (`tests/test_bgl.py`)
- [x] LSTM on BGL, three seeds: unstable (F1 0.17 to 0.38); word input and nearest-seen-template repairs tried, neither reliable (`scripts/bgl_lstm_study.py`, `scripts/bgl_lstm_nearest.py`)
- [x] HDFS LSTM three seeds: F1 0.81 to 0.89, AUC 0.999 (`scripts/hdfs_seed_check.py`)
- [ ] Not done: node-grouped sessions
