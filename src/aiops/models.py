"""The models that score a session. A higher score means more likely anomalous.

1. rule: a keyword-style baseline, "anything logged a warning or error is anomalous".
2. isolation forest: unsupervised. It never sees a label; it learns what typical sessions look like.
3. gradient boosting: supervised, learns from the labels.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from aiops.config import SEED
from aiops.sessions import Sessions


def features(sessions: Sessions, idx: np.ndarray | None = None, duration: bool = True) -> pd.DataFrame:
    """Per-session numbers: how often each message appears, plus length, duration, warnings and variety.

    Duration is not a stable feature: a session that starts near the end of the log is cut short by the end of the
    log (its later events have not happened yet), so durations shrink over time for reasons unrelated to failures.
    """
    idx = np.arange(len(sessions)) if idx is None else idx
    counts = sessions.counts[idx]
    table = pd.DataFrame(counts, columns=[f"event_{k}" for k in range(counts.shape[1])])
    table["n_events"] = counts.sum(axis=1)
    table["distinct_events"] = (counts > 0).sum(axis=1)
    if duration:
        table["duration_s"] = sessions.end[idx] - sessions.start[idx]
    table["problems"] = sessions.problems[idx]
    return table


def rule_score(sessions: Sessions, idx: np.ndarray) -> np.ndarray:
    return (sessions.problems[idx] > 0).astype(float)


def fit_isolation_forest(train: pd.DataFrame) -> IsolationForest:
    return IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(train)


def isolation_score(model: IsolationForest, table: pd.DataFrame) -> np.ndarray:
    return -model.decision_function(table)


def fit_lgbm(train: pd.DataFrame, y_train: np.ndarray, val: pd.DataFrame, y_val: np.ndarray) -> lgb.Booster:
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50,
              "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "scale_pos_weight": float((y_train == 0).sum() / max((y_train == 1).sum(), 1)),
              "seed": SEED, "verbosity": -1, "deterministic": True, "force_row_wise": True}
    sets = [lgb.Dataset(x, y) for x, y in ((train, y_train), (val, y_val))]
    return lgb.train(params, sets[0], num_boost_round=2000, valid_sets=[sets[1]],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def prefix_features(sessions: Sessions, length: int, idx: np.ndarray | None = None) -> pd.DataFrame:
    """The same features as `features` (without duration), computed from only the first `length` events."""
    idx = np.arange(len(sessions)) if idx is None else idx
    counts, problems = sessions.prefix(length)
    counts, problems = counts[idx], problems[idx]
    table = pd.DataFrame(counts, columns=[f"event_{k}" for k in range(counts.shape[1])])
    table["n_events"] = counts.sum(axis=1)
    table["distinct_events"] = (counts > 0).sum(axis=1)
    table["problems"] = problems
    return table
