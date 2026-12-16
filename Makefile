# Run `make help`. Uses the Python on PATH; on the author's laptop: make PY=/opt/anaconda3/bin/python3 ...
PY ?= python3

.PHONY: help test data baselines sequence artifacts reports serve
help:
	@echo "test       run the tests"
	@echo "data       parse the log, scan machines (needs data/raw/HDFS_v1)"
	@echo "baselines  rule, isolation forests, gradient boosting"
	@echo "sequence   train the next-event LSTM (about 8 minutes)"
	@echo "artifacts  deployed model, scores, incidents"
	@echo "reports    every evaluation script (long: includes rolling-origin and the language-model agent run)"
	@echo "serve      start the service on port 8300"

test:
	$(PY) -m pytest -q

data:
	$(PY) scripts/prepare.py
	$(PY) scripts/scan_nodes.py

baselines:
	$(PY) scripts/run_baselines.py

sequence:
	$(PY) scripts/run_sequence.py

artifacts:
	$(PY) scripts/build_artifacts.py
	$(PY) scripts/build_incidents.py

reports: artifacts
	$(PY) scripts/intervals.py
	$(PY) scripts/ablation.py
	$(PY) scripts/error_analysis.py
	$(PY) scripts/node_rca.py
	$(PY) scripts/incident_eval.py
	$(PY) scripts/early_detection.py
	$(PY) scripts/drift_replay.py
	$(PY) scripts/parser_eval.py
	$(PY) scripts/retrieval_eval.py
	$(PY) scripts/agent_eval.py
	$(PY) scripts/rolling.py

serve:
	PYTHONPATH=src $(PY) -m uvicorn aiops.api:app --port 8300
