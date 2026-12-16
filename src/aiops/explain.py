"""Why did the model flag this session?

LightGBM can return, for one session, how much each feature pushed the score up or down (TreeSHAP values). The
contributions plus a fixed base value add up exactly to the model's raw score, which the tests check.

What this explains: which features moved the model's score. What it does not explain: why the cluster misbehaved.
A feature that pushes the score up is a clue to look at, not a proven cause.
"""

import numpy as np
import pandas as pd


def contributions(booster, table: pd.DataFrame):
    """(contributions per feature, base value) for each row. Raw scores are on the log-odds scale."""
    full = booster.predict(table, pred_contrib=True)
    return full[:, :-1], full[:, -1]


def top_reasons(booster, table: pd.DataFrame, templates: list[str], top: int = 5) -> list[dict]:
    """The features that pushed one session's score up the most (table must hold exactly that one row)."""
    assert len(table) == 1
    pushes, _ = contributions(booster, table)
    names = list(table.columns)
    out = []
    for j in np.argsort(-pushes[0])[:top]:
        if pushes[0, j] <= 0:
            break
        name = names[j]
        out.append({"feature": name, "value": float(table.iloc[0, j]), "contribution": float(pushes[0, j]),
                    "template": templates[int(name.split("_")[1])] if name.startswith("event_") else None})
    return out
