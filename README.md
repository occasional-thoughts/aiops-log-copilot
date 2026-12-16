# AIOps log copilot

Detects anomalous sessions in real system logs, explains them, groups alerts into incidents that point at a machine, watches for drift, proposes (never executes) remediation behind an approval gate, and answers questions through a grounded, tool-calling assistant. Built as a project for an ML and Agentic AI internship on autonomous IT operations.

Status: code complete, 112 tests passing, every number below comes from a file in `reports/`. The Docker image has been built and run, CI runs on GitHub (the tests that need no downloaded data), and a second dataset (BGL) has been run, with weak results for the unsupervised models (below).

## The result that matters most

On one time split (newest 20% of sessions, 115,013 sessions, 1,679 anomalous) the sequence model scored F1 0.757. Across four rolling-origin folds it scores 0.92, 0.09, 0.96 and 0.80 (mean 0.69). The collapse in the second fold is a real workload shift, and the project measures it, detects it, and tests a fix. A single split would have hidden this.

## Detection results

Test split, cut-offs chosen on validation, test scored once. Intervals are 95% bootstrap over sessions (`reports/intervals.json`). Rolling columns are F1 over four folds (`reports/rolling.json`).

| Method | Labels used | Precision | Recall | F1 (95% interval) | Rolling F1: mean, min, max |
| --- | --- | --- | --- | --- | --- |
| Keyword rule | no | 1.000 | 0.248 | 0.398 (0.372 to 0.422) | 0.56, 0.32, 0.76 |
| Isolation forest, no duration | no | 0.364 | 0.914 | 0.521 (0.507 to 0.536) | 0.53, 0.08, 0.94 |
| Next-event LSTM, biggest surprise | normal sessions only | 0.617 | 0.980 | 0.757 (0.745 to 0.771) | 0.69, 0.09, 0.96 |
| Gradient boosting, no duration | yes | 1.000 | 0.997 | 0.999 (0.997 to 1.000) | 0.99, 0.97, 1.00 |

How to read it:

- Gradient boosting is stable but not a measure of real-world skill. The labels were produced by rules over the log messages. An ablation (`reports/ablation.json`) removes its most important feature one at a time and retrains: F1 is 0.995 or better with up to 4 features removed, about 0.94 with 5 to 7 removed, 0.63 to 0.70 with 8 to 13 removed, and 0.36 with 14 removed. So the score rests on a broad set of message types, and says little about anomalies no rule covers.
- The LSTM never sees an anomaly in training. It is the informative result, and also the fragile one (see drift).
- Training-seed check (`scripts/hdfs_seed_check.py`, `reports/hdfs_seed_check.json`): the reported LSTM run uses seed 42. Seeds 0, 1 and 2 give test F1 0.890, 0.823 and 0.812 with AUC 0.9996, 0.9991 and 0.9994. The ranking is stable; F1 moves with where the validation-chosen cut-off lands (precision 0.69 to 0.82), and the reported 0.757 is below all three, so it is not a lucky draw.
- Fixed alert budgets (`reports/intervals.json`): the 3.4-hour test period holds about 500 true anomalies an hour. At a budget of 500 alerts an hour, precision is 1.00 for gradient boosting, 0.88 for the LSTM and 0.70 for the isolation forest.

## Drift: found, detected, partly repaired

- Cause (`scripts/drift_replay.py`): from hour 31 of the 38.7-hour log, the usual session shape changes (median 13 events instead of 19). Models trained on earlier data flag about 59% of normal traffic afterwards (isolation forest F1 0.05, LSTM 0.05).
- Monitor (`src/aiops/drift.py`): population stability index of session profiles against the previous hour, plus an alert-rate check. It triggered in all five hours when the isolation forest misfired, missed none, and raised one trigger in an hour where the forest was fine. It also fires in 6 of the 9 hours of the busy early period, so it is noisy there. The limits were set after looking at this one event, so this shows the monitor behaves sensibly on one real shift, not that it generalises.
- Retrain on trigger (`scripts/retrain_on_trigger.py`): retraining the LSTM on data up to two hours after the trigger brings its flag rate back to 3.3% and F1 to 0.66 (precision 0.49, recall 0.998) on hours 35 to 38. Retraining the isolation forest the same way does not help (still flags 59%): two hours of the new workload are too rare in its training mix to change what it treats as typical.

### What I tried to fix the drift failures, and what worked

Run after the first version of this README (`scripts/recalibrate_eval.py`, `scripts/forest_window.py`). The stale models still rank sessions well in the drifted hours (average precision 0.75 to 0.85); what fails is the fixed cut-off, so I tried two repairs.

- A cut-off that re-sets itself from recent scores (`src/aiops/recalibrate.py`, no labels, only the past, can only raise the cut-off). It did not work. Hourly bins cannot react to a shift that lasts one hour (the 33,683 sessions of hour 31 were 98% flagged). Ten-minute bins react, but then also suppress real bursts of failures: on the four original folds the sequence model's mean F1 fell from 0.68 to 0.61, and the gradient-boosting control from 0.99 to 0.90. A gate on the alert rate did not tell drift from bursts. One setting (10-minute bins, 60-minute trail, gated) looked good on those four folds (sequence model mean 0.79, worst fold 0.69), but I picked it by looking at them. On three new origins it gave no benefit and cost a little (sequence model mean 0.70 to 0.66; at origin 0.68 the isolation forest still flagged 47% of normal sessions). Not adopted and not used by the service (`reports/recalibrate.json`, `reports/recalibrate_heldout.json`).
- Training the isolation forest only on recent data. This helped, unevenly (`reports/forest_window.json`, seven origins, window fixed at 12 hours before scoring). Mean F1 0.63 against 0.54 with all history. It rescued three origins where the old forest flagged most traffic (0.60: 0.63 to 0.97; 0.68: 0.07 to 0.59; 0.75: 0.45 to 0.72), hurt one (0.52: 0.95 to 0.50), and cannot help at the original shift (0.45, F1 0.08 either way) because the new workload is not in any recent data until it arrives. A 6-hour window did better still (mean 0.74), but I would be choosing it from these results, so it is a hint, not a result. One random seed per origin. Not tested for the LSTM, where retraining on a trigger already worked.

So the drift failure is mitigated, not fixed: retraining repairs the LSTM after a trigger, a short training window helps the isolation forest in most cases, and nothing here handles the first hour of a sudden shift.

## Early detection and streaming

- `src/aiops/stream.py` takes log lines one at a time, scores open sessions at checkpoints (4, 8, 16, 32 events) and when they go quiet, alerts once per session, surfaces message types the model has never seen instead of dropping them, and frees a session's memory when it closes.
- Replaying 400,000 raw lines: about 17,000 lines a second, and its decisions on the 346 sessions seen in full match the offline rule exactly (`reports/early_detection.json`). That is a small number of sessions, so it is a consistency check, not a benchmark.
- How early? Only 229 of 1,679 test anomalies (13.6%) can be alerted before the session ends at 95% validation precision, with zero false alarms on test and a median lead of 84 seconds. The other 86% only reveal themselves when the session closes. A first attempt that scored session prefixes with the whole-session model flagged nearly every normal session at 3 to 8 events (not kept in the reports), which is why the early model is trained on prefixes.

## Machines and incidents

- Anomalies concentrate on a few machines (`scripts/node_rca.py`): 6 of 203 machines beat a permutation null that allows for checking all of them, with alert rates up to 6.0 times the overall rate.
- That concentration is episodic, not permanent: the ranking of machines in the oldest 60% of the log has rank correlation -0.04 with the newest 20%. Each flagged machine has bursts (one machine was 91% anomalous in one hour and quiet otherwise).
- So an incident is defined as a burst: a machine plus a 15-minute window where alerts exceed chance (`src/aiops/incidents.py`, fixed settings, no tuning). Results are mixed (`reports/incident_eval.json`): in the busy validation period 28 incidents hold 55% of alerts and the incident members of the sequence model's alerts are 99% true against 86% for isolated alerts. In the calm test period only 4 incidents hold 8% of alerts, and the sequence model's 3 test incidents are mostly false alarms (33% true), which shows its false alarms are systematic, not random noise.
- There is no ground truth for which machine was faulty. These are leads, not causes.

## Log parsing

`src/aiops/drain.py` is a Drain-style template miner written from scratch. On 558,782 sampled lines against the dataset's own 29 message types (`reports/parser_eval.json`): the hand-written mask parser scores 0.998 grouping accuracy, Drain with default settings 0.846, and Drain with settings chosen on a different sample of lines 0.998. The mask parser was written for HDFS, so the comparison favours it. In an open-world test, Drain trained without three message types called 100% of their lines novel and 0.00% of known lines novel.

## Assistant, safety and evaluation

- Tools: score a block, explain it (TreeSHAP), say whether it belongs to an incident, find similar past incidents, show its timeline, report on a machine, list the worst blocks, machines and incidents, and search the runbook (TF-IDF and `bge-m3` embeddings fused).
- Answers are composed by code from tool results. A check (`assistant.verify`) re-reads every answer: each block id, machine address and number must come from a tool result or from the question.
- The language model sees the question and nothing from the logs, picks only an intent, and code runs a fixed plan for it. The model never supplies tool arguments; block ids and machine addresses must be named in the question and exist; the runbook search takes the user's question itself.
- Evaluation (`scripts/agent_eval.py`, 55 cases against the real data, written by me): keyword rules pass 47, the model choosing every step passes 48, the model choosing only the intent passes 52. The rules fail all 8 "unusual phrasing" cases by construction. The model's 3 failures are misclassified intents, and the argument guard turned them into harmless refusals or wrong-but-grounded answers. Step-by-step choice breaks the five-tool plan for block questions. The default is rules first, then the model only for phrasings no rule covers: it passes 53 of 55. Its 2 misses are one question about hosts read as being about a single machine, and one about stalling writes read as being about blocks (`reports/agent_eval.json`). These cases are not independent of my design.
- Retrieval (`reports/retrieval_eval.json`, 30 hand-written queries): top-1 accuracy is 0.73 for TF-IDF, 0.77 for embeddings and 0.83 for the fusion. With 30 queries those gaps are within noise.
- Two checks changed after I saw failures: a wrong expected value in one case, and the fixed help text being flagged by the grounding check. The judge also now ignores refused attempts when checking for unsafe arguments.

## Remediation proposals (dry run only)

`src/aiops/remediation.py`: for an incident, the dominant error category picks proposals from a fixed catalog (commands as text). Approving needs the approver token (`AIOPS_APPROVER_TOKEN`; unset means approvals are off), a name, and a reason for anything not low risk. "Executing" an approved proposal only records and returns what would be run. Every step is appended to a hash-chained audit log (`/api/audit`) that detects edits and deletions. The service has no user accounts: listing proposals and the audit log is open, and proposing is open too.

## Second dataset: BGL (a supercomputer log)

`src/aiops/bgl.py` and `scripts/run_bgl.py` read LogHub's BGL (4.7 million lines, BlueGene/L at LLNL, downloaded 16 Dec 2026 from the same Zenodo record as HDFS) and run the same models with the same protocol. BGL has no session id, so a session is a window of 100 consecutive lines, labelled anomalous if any line carries an alert tag. The window size is a choice. 47,480 windows, 10.1% anomalous. Same cut-off protocol as HDFS (time split, cut-offs on validation, test scored once). 95% intervals are bootstrap over windows (`reports/bgl.json`).

| Method | Precision | Recall | F1 (95% interval) | AUC | Share flagged on test |
| --- | --- | --- | --- | --- | --- |
| Keyword rule | 0.635 | 1.000 | 0.776 (0.760 to 0.799) | 0.973 | 13.4% |
| Isolation forest, no duration | 0.367 | 0.308 | 0.335 (0.306 to 0.365) | 0.858 | 7.1% |
| Gradient boosting, no duration | 0.750 | 0.641 | 0.692 (0.669 to 0.716) | 0.981 | 7.3% |
| Next-event LSTM, biggest surprise | 0.141 | 0.917 | 0.245 (0.233 to 0.262) | 0.752 | 55.0% |

What this shows:

- The first BGL run scored the LSTM at F1 0.168 (AUC 0.634), no better than flagging every window. Cause found afterwards: the sequence model reads at most 60 events per session, and BGL windows have 100, so it never saw the last 40 lines of any window. With the whole window it scores F1 0.245, AUC 0.752, AP 0.180 against a base rate of 0.085. That looked like a real improvement and is weak either way: its cut-off still flags 55% of test windows, and it is far behind the keyword rule and gradient boosting (`reports/bgl_before_fix.json` keeps the old run). **Correction after a three-seed check, below: both the before and after numbers are single runs and the seed-to-seed spread on BGL is larger than the difference, so the fix is not demonstrated.**
- Window size was compared on validation data only (`scripts/bgl_windows.py`, `reports/bgl_windows.json`). Windows of 20, 50, 100 and 200 lines give LSTM validation AUC 0.64, 0.63, 0.68 and 0.64, within run-to-run noise (the same 100-line setting gave 0.72 and 0.68 in two runs). Longer windows helped the isolation forest (AUC 0.61, 0.63, 0.72, 0.77), but not the LSTM. I kept 100 lines, the usual choice. Two other ways of combining surprises (average, mean of the three biggest) were no better.
- The keyword rule wins on F1 because BGL severity levels (FATAL, ERROR) nearly define the alert tag.
- Likely reasons the LSTM is weak, not tested: BGL messages are far more varied (317 templates after folding rare ones, against 54), alerts are often single lines rather than unusual sequences, and fixed windows cut incidents arbitrarily.
- Reader fixes found only by running real data: template ids overflowed 16 bits (BGL has over 11,000 distinct messages even after masking numbers), so ids are 32-bit and messages seen fewer than 100 times share one "rare" template (chosen from vocabulary size, not labels); bare hex words are masked; and lines with an empty message (34,470 of them, FATAL entries) were being dropped.
- No other BGL-specific tuning was done. A sliding window was not tried.

### The BGL LSTM across seeds, and two repairs from the papers that did not work

`scripts/bgl_lstm_study.py` and `scripts/bgl_lstm_nearest.py` (`reports/bgl_lstm_study.json`, `reports/bgl_lstm_nearest.json`) train the same model with seeds 0, 1 and 2, same split and cut-off rule as before, 12 epochs at most.

| LSTM variant | Test F1 per seed | Test AUC per seed | Share flagged per seed |
| --- | --- | --- | --- |
| Template ids only (the existing model) | 0.170, 0.168, 0.383 | 0.794, 0.644, 0.902 | 91%, 92%, 8% |
| Ids plus each message's words as input | 0.386, 0.170, 0.328 | 0.765, 0.534, 0.717 | 24%, 92%, 14% |
| Unseen messages mapped to the most similar seen one | 0.261, 0.242, 0.373 | 0.577, 0.573, 0.799 | 13%, 51%, 31% |

- The model is not stable on BGL. The same code gives F1 0.17 or 0.38 and flags 91% or 8% of windows depending only on the seed. The single numbers earlier in this section (F1 0.168 before the read-length fix, 0.245 after) sit inside that spread, so I cannot claim the read-length fix helped, though reading only 60 of 100 events was still a bug worth fixing.
- Diagnosis the papers predict, confirmed: 84% of test windows (8,013 of 9,496) contain a template that appears in no training window, and in the seed-0 run, which flagged 91% of everything, every one of them was flagged (against 43% of the windows without one).
- Neither repair worked reliably. Adding words to the input moved mean test F1 from 0.24 to 0.30 and mean AUC from 0.78 to 0.67; mapping unseen messages to similar ones moved them to 0.29 and 0.65. Both differences are smaller than the spread between seeds. Three seeds is also too few to say they do nothing.
- Conclusion for this project: on BGL the unsupervised next-event model is not dependable here. The word-count gradient-boosting model below is what works, and it uses labels.

### What other people found on this problem, and what I changed because of it

I read two papers that evaluate the same kind of models on the same BGL data and checked what applied here.

- Le and Zhang, [Log-based Anomaly Detection with Deep Learning: How Far Are We?](https://arxiv.org/abs/2202.04301) (ICSE 2022), re-ran DeepLog, LogAnomaly, PLELog, LogRobust and a CNN. They report that next-event models fall apart on BGL once the split is by time: DeepLog goes from F1 0.927 with a random split to 0.426 with a chronological one (precision 0.27, recall 0.99), and they explain it as the model treating every unseen message as an anomaly, so it raises many false alarms. That is the same pattern as my LSTM (recall 0.92, precision 0.14, 55% of windows flagged), so the weak LSTM is the expected outcome for this kind of model and not only a bug of mine. They also report that the supervised models that read the meaning of messages (LogRobust, CNN) hold up under the chronological split (F1 0.97 and 0.91), and that random splits leak the future. This project already splits by time. I took the points that models should see message meaning, not only template ids.
- Zhang et al., [Robust Log-based Anomaly Detection on Unstable Log Data](https://www.microsoft.com/en-us/research/?p=590017) (LogRobust, FSE 2019), turns each message into a vector of its words so that a new or reworded message still looks like the ones it resembles, and classifies with an attention LSTM. I did not rebuild that. I took its idea in the cheapest form: count the words in each window's messages.

The change (`bgl.read_words`, `scripts/bgl_semantic.py`, `reports/bgl_semantic.json`): a table of how often each of 512 words appears in each window, added next to the template counts. Chosen before looking at any score: gradient boosting with the words against the existing gradient boosting, on the same split and cut-off rule, scored once on test.

| Method | Precision | Recall | F1 (95% interval) | AUC | False alarm rate |
| --- | --- | --- | --- | --- | --- |
| Gradient boosting, template counts (existing) | 0.750 | 0.641 | 0.692 (0.669 to 0.716) | 0.981 | 2.0% |
| Gradient boosting, template counts and words | 0.855 | 0.935 | 0.893 (0.879 to 0.909) | 0.992 | 1.5% |
| Gradient boosting, words only | 0.876 | 0.826 | 0.851 (0.830 to 0.868) | 0.985 | 1.1% |

It now beats the keyword rule (F1 0.776, 0.760 to 0.799), which the template-count version did not. Check across time (`scripts/bgl_semantic_rolling.py`, seven origins fixed in advance, `reports/bgl_semantic_rolling.json`): F1 is higher with words at six of seven origins (mean 0.456 to 0.658; for example 0.425 to 0.893 and 0.510 to 0.923) and lower at one, origin 0.20, where the test part has under 1% anomalies (0.411 to 0.208). So the gain is large on average and not uniform.

What it does not show:
- It is one run per setting, on one dataset, and I did not repeat it with other seeds.
- BGL's alert tags are assigned from the type of message, so a model that reads message words can partly learn the labelling rule. The template-count baseline can too, so the comparison is fair, but 0.89 is not a measure of finding failures nobody has seen.
- The same idea did not help the isolation forest (word directions added to its features gave F1 0.23, 62% of normal windows flagged; words alone gave F1 0.45 with a lower AUC, 0.78). I did not try word features in the LSTM, which is the model the papers' argument most directly concerns.
- The word list (words on at least 200 lines) is counted over the whole log including the test period. It uses no labels, but it is not a pure train-only choice.
- The papers also show that grouping BGL by node instead of fixed windows gives much higher scores (F1 above 0.99 for every model in their table). I did not try it: it changes what is being alerted on, and a window that holds one node's whole history is easy to label.

## Docker

`docker build -t aiops-log-copilot:local .` works (image 1.07 GB; `.dockerignore` keeps the 743 MB BGL log out of the build). I ran the image and checked health, incidents, the runbook answer, metrics, and the approval flow: a proposal without the token was refused (403), a wrong token was refused (403), the right token approved it, execution returned a dry-run command, and the audit log recorded proposed, approved, executed (dry run). The container reaches a language model only through `host.docker.internal`; without one it falls back to the rules.

## Run

On this laptop use `/opt/anaconda3/bin/python3` (`make PY=/opt/anaconda3/bin/python3 ...`).

    make data artifacts      # parse, scan machines, train deployed model, build incidents
    make sequence            # LSTM (about 8 minutes)
    make reports             # every evaluation (long)
    make test
    make serve               # then open http://127.0.0.1:8300

API: `/api/health`, `/api/blocks/{id}`, `/api/blocks/{id}/explain`, `/api/anomalies`, `/api/incidents`, `/api/incidents/{id}`, `POST /api/incidents/{id}/proposals`, `/api/proposals`, `POST /api/proposals/{id}/decision`, `POST /api/proposals/{id}/execute`, `/api/audit`, `POST /api/ask`, `/api/metrics` (Prometheus text, request ids and JSON request logs).

## Limits

- One cluster, one 38.7-hour log. Nothing here shows the models work on another system.
- The supervised labels came from rules, so supervised scores are an upper bound for this dataset.
- Machine, incident and drift settings were fixed or set after looking at this log. They are demonstrated on it, not validated elsewhere.
- Most anomalies cannot be caught early on this data (86% show up only at session close).
- The LSTM's false alarms are systematic and cluster in time.
- Explanations show what moved the model's score. Runbook notes are generic.
- The assistant answers only about named blocks and machines, and its tool plans are fixed.
- Nothing here works on another system without retraining, and the BGL run shows the unsupervised models can fail outright on one.
- Scores of the LSTM depend on the training seed: small on HDFS (F1 0.81 to 0.89), very large on BGL (F1 0.17 to 0.38). Most numbers here are one seed.
- CI on GitHub runs only the tests that do not need the downloaded data (104 passed, 1 skipped); it does not rerun the experiments.
