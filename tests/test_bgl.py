import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aiops import bgl, models, sessions

SAMPLE = [
    "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected",
    "- 1117838573 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.53.276129 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected",
    "KERNDTLB 1117838580 2005.06.03 R04-M0-N8-C:J02-U01 2005-06-03-15.43.00.1 R04-M0-N8-C:J02-U01 RAS KERNEL FATAL data TLB error interrupt",
    "- 1117838590 2005.06.03 R04-M0-N8-C:J02-U01 2005-06-03-15.43.10.1 R04-M0-N8-C:J02-U01 RAS KERNEL INFO generating core.2275 at 0x1f3a",
    "this is not a log line",
    "- 1117838600 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.43.20.1 R02-M1-N0-C:J12-U11 RAS APP INFO generating core.9999 at 0xffee",
]


def test_windows_are_labelled_anomalous_if_any_line_carries_an_alert_tag():
    events, blocks, templates, labels, skipped = bgl.read_log(SAMPLE, window=2)
    assert skipped == 1 and len(blocks) == 3
    assert labels.tolist() == [0, 1, 0]                       # the second window holds the KERNDTLB line


def test_node_names_hex_and_numbers_are_masked_into_shared_templates():
    _, _, templates, _, _ = bgl.read_log(SAMPLE, window=100, min_count=1)
    assert "instruction cache parity error corrected" in templates
    assert any(t == "generating core.<NUM> at <HEX>" or t == "generating core<PATH> at <HEX>" or "<HEX>" in t for t in templates)
    assert len([t for t in templates if t.startswith("generating core")]) == 1       # the two core messages share one template


def test_levels_are_recorded_and_the_tables_feed_the_normal_pipeline():
    events, blocks, templates, labels, _ = bgl.read_log(SAMPLE, window=2)
    assert events["level"].tolist() == [0, 0, 2, 0, 0]
    s = sessions.build(events, blocks, len(templates))
    assert len(s) == 3 and s.problems.tolist() == [0.0, 1.0, 0.0]
    assert models.features(s, duration=False).shape[0] == 3


def test_the_bgl_run_script_works_end_to_end_on_a_made_up_log():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_bgl", Path(__file__).resolve().parents[1] / "scripts" / "run_bgl.py")
    run_bgl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_bgl)
    rng = np.random.default_rng(0)
    normal = ["INFO instruction cache parity error corrected", "INFO generating core.{n}", "INFO ciod: LOGIN chdir({n}) ok", "INFO job {n} started"]
    lines = []
    for i in range(30000):
        bad = rng.random() < 0.004
        text = "FATAL data TLB error interrupt" if bad else rng.choice(normal).format(n=int(rng.integers(0, 999)))
        tag = "KERNDTLB" if bad else "-"
        lines.append(f"{tag} {1117838570 + i} 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.1 R02-M1-N0-C:J12-U11 RAS KERNEL {text}")
    events, blocks, templates, labels, _ = bgl.read_log(lines, window=50)
    result = run_bgl.run(events, blocks, templates, labels, epochs=1)
    assert result["windows"] == 600 and {"keyword rule", "isolation forest, no duration", "gradient boosting",
                                         "sequence model (biggest surprise)"} <= set(result)
    assert result["gradient boosting"]["f1"] > 0.5                  # the planted error message is easy to learn


def test_rare_messages_share_one_template_and_the_vocabulary_can_exceed_16_bits():
    lines = [f"- {1117838570 + i} 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.{i:06d} R02-M1-N0-C:J12-U11 RAS KERNEL INFO common message\n" for i in range(40)]
    lines += [f"- {1117838700 + i} 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.{i:06d} R02-M1-N0-C:J12-U11 RAS KERNEL INFO odd word{'x' * i}\n" for i in range(1, 4)]
    events, blocks, templates, labels, skipped = bgl.read_log(lines, window=10, min_count=5)
    assert templates == [bgl.RARE, "common message"]
    assert events["event"].dtype == "int32" and events["event"].iloc[-1] == 0 and events["event"].iloc[0] == 1
    events, _, templates, *_ = bgl.read_log(lines, window=10, min_count=1)
    assert len(templates) == 4 and bgl.RARE not in templates


def test_bare_hex_words_are_masked_but_plain_words_are_not():
    assert bgl.mask("iar 003a92a0 dear 0129a5c8") == "iar <HEX> dear <HEX>"
    assert bgl.mask("cafe is a word, deadbeef too") == "cafe is a word, deadbeef too"       # no digit: left alone


def test_a_line_with_an_empty_message_is_read_not_skipped():
    line = "KERNDTLB 1120866514 2005.07.08 R02-M1-N8-C:J13-U01 2005-07-08-16.48.34.004234 R02-M1-N8-C:J13-U01 RAS KERNEL FATAL\n"
    events, blocks, templates, labels, skipped = bgl.read_log([line], window=10, min_count=1)
    assert skipped == 0 and len(events) == 1 and labels.tolist() == [1]


def test_word_table_lines_up_with_the_windows_and_shares_words_across_messages():
    lines = [f"- {1117838570 + i} 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.{i:06d} R02-M1-N0-C:J12-U11 RAS KERNEL INFO {m}\n"
             for i, m in enumerate(["instruction cache parity error corrected"] * 6 + ["data cache parity error corrected"] * 6 + ["this is not parsed"] * 0)]
    lines.insert(3, "not a log line\n")
    _, blocks, _, _, skipped = bgl.read_log(lines, window=4, min_count=1)
    words, vocabulary = bgl.read_words(lines, window=4, min_lines=2)
    assert skipped == 1 and words.shape[0] == len(blocks) == 3
    for shared in ("cache", "parity", "error", "corrected"):
        assert shared in vocabulary
    col = vocabulary.index
    assert words[0, col("instruction")] == 4 and words[2, col("data")] == 4 and words[0, col("data")] == 0
    assert words[1, col("instruction")] == 2 and words[1, col("data")] == 2      # window 1 holds two of each kind
    assert words[:, col("cache")].sum() == 12
