# Decisions and blockers

## 16 Dec 2026
- Split by time (60/20/20), not at random, so the test sessions are the newest.
- Cut-offs and the choice between variants are made on validation only. Test is scored once per model.
- Duration is dropped from a second isolation forest, because sessions near the end of the log are cut short by the end of the log (median duration falls from about 47,000 s in the oldest tenth to under 1,100 s in the newest). Both versions are reported.
- Honest note on that finding: I noticed the duration problem after seeing the isolation forest fail on test, and I looked at durations across the whole log, including the test period, to diagnose it. The reason (the log ends, so late sessions are cut short) is general and would hold without looking at test, but the choice was not made blind. Result: flagged share 4.4% on validation and 3.7% on test (was 5.9% and 14.3%), test F1 0.52 (was 0.17).
- The deployed gradient boosting model also leaves out duration, for the same reason, decided before measuring it. Its test scores are in `reports/deployed.json`.
- The assistant never shows tool results to the language model (so log text cannot instruct it), and composes answers from tool results in code.
- Explanations use LightGBM's built-in TreeSHAP (`pred_contrib=True`), not the `shap` package: installing it would download a new package, and only the dataset download was approved.
- Not committed or pushed anywhere. The home folder is a git repository and this project has no repository of its own.

## Blockers
- Docker image build and run: `Dockerfile` and `requirements-service.txt` are written, but building would download Python packages from the internet (and start the Docker engine), and only the HDFS dataset download was approved. Run when approved: `colima start && docker build -t aiops-log-copilot . && docker run -p 127.0.0.1:8300:8300 aiops-log-copilot`. Not verified yet.

## Round 2 decisions (16 Dec 2026)
- Incident grouping parameters (15-minute windows, at least 5 alerts, binomial p below 1e-9) were fixed before looking at results and not tuned. Results are mixed: in the busy validation period 28 incidents hold 55% of alerts; in the calm test period only 4 incidents hold 8%, and the sequence model's 3 test incidents are mostly false alarms (33% true). Both are reported.
- Machine-level concentration is real (6 machines beat a permutation null that allows for looking at 202 machines) but does not persist: rank correlation of machine alert rates between the oldest 60% and newest 20% is -0.04. Reported as "episodic", not as "bad machines". There is no ground truth for faulty machines, so nothing here proves a cause.
- Drain settings (depth 3, similarity 0.7) were chosen on a sample of lines disjoint from the evaluation sample. The default settings (0.846 grouping accuracy) are reported next to the tuned ones (0.998), and the mask parser (0.998), which was written for HDFS and is not a fair comparison for unknown systems.
- Rolling-origin evaluation fixes the sequence model's scoring variant (biggest surprise) in advance, so no variant is chosen on test in any fold.
- Ablation drops features by gain rank and retrains; it measures dependence on the top features, not a causal claim about the labelling rules.
- Early alerts use a separate prefix-trained model with a strict cut-off (95% validation precision); the verdict when a session closes still comes from the deployed whole-session model. Scoring prefixes with the whole-session model flagged nearly every normal session in a first attempt.
- The drift monitor's limits (PSI over 1.0 against the previous hour, alert rate over 3 times the validation share) were set after looking at hourly values of one real shift. The monitor was first built with a fixed reference period and triggered in almost every hour, so it was redesigned; the earlier version is not kept.
- The assistant's default chooser is rules first, then the model's intent classification only when no rule fits. Reason: in the 55-case evaluation, a model choosing every step passed 48 (it stops early), choosing only the intent passed 52, rules alone 47, rules then model 53. Cases were written by me and two evaluation bugs were fixed after seeing failures (a wrong expected value; the judge counting refused attempts as unsafe).
- BGL: reader and run script written and tested on a made-up log only. Running it on real data needs the BGL download (LogHub, Zenodo), which had not been approved at the time (superseded: the user approved it on 16 Dec 2026, see below).
- Remediation commands are text in a catalog and are never run; there are no user accounts, so only decisions and execution need the approver token.
- 16 Dec 2026: the user approved the BGL.zip download (57.5 MB, LogHub Zenodo record 8196385) and the Docker build. BGL is in data/raw/BGL (untrusted download, not committed). Reader fixes made after real data failed: 32-bit template ids, masking of bare hex words, `min_count=100` folding of rare messages (chosen from vocabulary size: 11,020 templates made a dense count table too large for memory and thrashed the machine), and reading lines with an empty message.
- BGL sessions are windows of 100 lines labelled by any alert tag. Results were not tuned after seeing them: the LSTM is no better than flagging everything, the keyword rule wins on F1. Reported as is.
- Dockerfile now copies the machine and incident data, and `.dockerignore` excludes data/raw so the BGL log is not sent as build context.
- 16 Dec 2026, failure fixes. BGL: the LSTM read only 60 of 100 events per window (MAX_SEQUENCE); fixed by passing the window length (F1 0.168 to 0.245, AUC 0.634 to 0.752), still weak. Window size chosen on validation AUC only, kept at 100 because differences were inside run-to-run noise. Old results kept in reports/bgl_before_fix.json.
- Drift: a self-adjusting cut-off (src/aiops/recalibrate.py) was tried in three designs, each made after the previous one failed on the same four folds (hourly: too slow; 10-minute: suppresses real bursts; gated: does not separate drift from bursts). A fourth setting that looked best on those folds did nothing on three new origins. Not adopted; the module stays as a documented experiment. The gradient-boosting control was hurt by it, so it would only ever have applied to unsupervised models.
- Isolation forest trained on the last 12 hours only (window fixed before scoring) improved mean F1 from 0.54 to 0.63 over seven origins, with one clear loss. Not wired into the service, which deploys gradient boosting. One random seed per origin.
- Not changed because they are limits of the data rather than bugs: early detection reaching only 13.6% of anomalies, incident grouping barely helping in the calm period, and the two assistant misses.

## BGL word features from the literature (16 Dec 2026)
- Why: Le and Zhang (ICSE 2022) and LogRobust (FSE 2019) say models keyed on template ids treat unseen messages as anomalies and that word-level (semantic) input holds up on time-ordered BGL. My LSTM and gradient boosting showed the same weakness.
- Chosen before scoring: gradient boosting with a window-by-word count table (512 words, at least 200 lines) next to the template counts, against the existing gradient boosting; isolation forest with 30 SVD directions of the same table against the existing forest; words-only versions as controls. Test scored once.
- Result: gradient boosting F1 0.692 to 0.893 (intervals 0.669 to 0.716 and 0.879 to 0.909); rolling origins: better at 6 of 7 (mean 0.456 to 0.658), worse at origin 0.20 (0.411 to 0.208). Isolation forest did not benefit.
- Not adopted into the service: the service reads HDFS, where template ids are already close to a complete description (54 templates). This lives in the BGL path only.
- Not tried: word input to the LSTM, node-based grouping (it changes the unit being scored).

## BGL LSTM and seeds (16 Dec 2026)
- Found by running three seeds: BGL LSTM test F1 0.17, 0.17, 0.38 for identical code. Earlier BGL LSTM numbers were single runs, so the claim that the read-length fix improved it is withdrawn (the fix itself stays, it removed a real bug).
- Diagnosis from the literature confirmed: 84% of test windows hold a template unseen in training.
- Tried and not adopted: word inputs to the LSTM; mapping unseen templates to the most similar seen one (LogAnomaly's idea). Neither beat the seed spread.
- HDFS LSTM across seeds: F1 0.890, 0.823, 0.812, AUC 0.999 each. The reported 0.757 (seed 42) is at the low end, so it stays as the headline rather than being replaced by the best seed.
