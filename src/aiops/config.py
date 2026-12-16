"""Paths and settings."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("AIOPS_DATA", ROOT / "data"))
RAW = DATA / "raw" / "HDFS_v1"            # the unzipped LogHub HDFS_v1 files
EVENTS = DATA / "events.parquet"          # one row per (block, log line)
META = DATA / "meta.json"                 # block ids and the list of templates
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

SPLIT = (0.6, 0.2, 0.2)                   # train, validation, test: by time, oldest first
SEED = 42
MAX_SEQUENCE = 60                         # the sequence model reads at most this many events per block
