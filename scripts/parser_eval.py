"""How well do the two parsers recover the dataset's own message types, and how do they treat unseen ones?

Ground truth: the 29 message types in `HDFS.log_templates.csv`, matched to every sampled line. A parser is scored by
grouping accuracy, the standard measure in log-parsing benchmarks: a line is correct only if its parser group holds
exactly the lines of one true message type.

    python scripts/parser_eval.py
Drain's settings are chosen on one sample of lines (every 100th, offset 50) and scored on a different sample (every
20th, offset 0). The two samples share no line. The default settings are reported as well.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import parse
from aiops.config import RAW, REPORTS
from aiops.drain import Drain


def truth_patterns():
    rows = (RAW / "preprocessed" / "HDFS.log_templates.csv").read_text().splitlines()[1:]
    out = []
    for row in rows:
        event, template = row.split(",", 1)
        literal = [re.escape(part) for part in template.split("[*]") if part]
        out.append((event, re.compile(".*?".join(literal), re.S), sum(len(x) for x in literal)))
    return out


def sample(patterns, step: int, offset: int):
    contents, truth = [], []
    with open(RAW / "HDFS.log", errors="replace") as handle:
        for n, line in enumerate(handle):
            if n % step != offset:
                continue
            found = parse.LINE.match(line.rstrip("\n"))
            if not found:
                continue
            content = found.group(5)
            hits = [(length, event) for event, pattern, length in patterns if pattern.search(content)]
            if hits:
                contents.append(content)
                truth.append(max(hits)[1])           # when several match, the one with the most literal text
    return contents, truth


def grouping_accuracy(truth: list[str], predicted: list) -> float:
    by_truth, by_pred = defaultdict(set), defaultdict(set)
    for t, p in zip(truth, predicted):
        by_truth[t].add(p)
        by_pred[p].add(t)
    return sum(1 for t, p in zip(truth, predicted) if len(by_pred[p]) == 1 and len(by_truth[t]) == 1) / len(truth)


def run_drain(contents, **settings):
    d = Drain(**settings)
    return d, [d.add(c) for c in contents]


def main() -> None:
    patterns = truth_patterns()
    tune_x, tune_y = sample(patterns, 100, 50)
    test_x, test_y = sample(patterns, 20, 0)
    print(f"tuning sample {len(tune_x):,} lines, evaluation sample {len(test_x):,} lines")

    grid = [(depth, sim) for depth in (3, 4, 5) for sim in (0.4, 0.5, 0.6, 0.7, 0.8)]
    tuned = {g: grouping_accuracy(tune_y, run_drain(tune_x, depth=g[0], similarity=g[1])[1]) for g in grid}
    best = max(tuned, key=lambda g: (tuned[g], -abs(g[1] - 0.5)))
    print("best settings on the tuning sample: depth", best[0], "similarity", best[1], f"({tuned[best]:.3f})")

    masked = [parse.mask(c) for c in test_x]
    default_drain, default_pred = run_drain(test_x)
    tuned_drain, tuned_pred = run_drain(test_x, depth=best[0], similarity=best[1])
    result = {"lines": len(test_x), "true_types": len(set(test_y)), "tuned_on": {"lines": len(tune_x), "depth": best[0], "similarity": best[1]},
              "mask parser": {"groups": len(set(masked)), "grouping_accuracy": grouping_accuracy(test_y, masked)},
              "drain default (depth 4, similarity 0.5)": {"groups": len(set(default_pred)), "grouping_accuracy": grouping_accuracy(test_y, default_pred)},
              "drain tuned on the other sample": {"groups": len(set(tuned_pred)), "grouping_accuracy": grouping_accuracy(test_y, tuned_pred)}}

    # Open-world test: learn from lines of all but three message types, then see what happens with the held-out types.
    held = sorted(set(test_y), key=lambda t: -test_y.count(t))[8:11]     # mid-frequency types
    learn = [c for c, t in zip(test_x, test_y) if t not in held]
    d = Drain(depth=best[0], similarity=best[1])
    for c in learn[: len(learn) // 2]:
        d.add(c)
    later = learn[len(learn) // 2:]
    unseen = [c for c, t in zip(test_x, test_y) if t in held]
    result["open_world"] = {"held_out_types": held, "held_out_lines": len(unseen),
                            "held_out_lines_called_novel": sum(d.match(c) is None for c in unseen) / len(unseen),
                            "known_lines": len(later), "known_lines_wrongly_called_novel": sum(d.match(c) is None for c in later) / len(later)}
    result["drain_templates_tuned"] = tuned_drain.templates()
    for name in ("mask parser", "drain default (depth 4, similarity 0.5)", "drain tuned on the other sample"):
        r = result[name]
        print(f"{name:42s} groups {r['groups']:3d}   grouping accuracy {r['grouping_accuracy']:.3f}")
    o = result["open_world"]
    print(f"open world: {o['held_out_lines_called_novel']:.1%} of lines of unseen types called novel, "
          f"{o['known_lines_wrongly_called_novel']:.2%} of known-type lines wrongly called novel")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "parser_eval.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
