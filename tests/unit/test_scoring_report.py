import pandas as pd

from claimsqa.eval.report import accuracy_table, paired_diff, shared_retrieval_check, winloss


def frame(rows):
    df = pd.DataFrame(rows, columns=["label", "qid", "ordering", "dataset", "correct", "parsed",
                                     "status", "end_to_end", "retrieval_ref", "variant"])
    return df


ROWS = [
    # label, qid, ord, ds, correct, parsed, status, latency, ref, variant
    ("P", "q1", 0, "mmlu", True, True, "done", 2.0, "h@L4", ""),
    ("P", "q1", 1, "mmlu", False, True, "done", 4.0, "h@L4", ""),
    ("P", "q2", 0, "mmlu", True, True, "done", 2.0, "g@L4", ""),
    ("P", "q2", 1, "mmlu", True, True, "done", 2.0, "g@L4", ""),
    ("P0", "q1", 0, "mmlu", False, False, "done", 5.0, "h@L4", ""),
    ("P0", "q1", 1, "mmlu", False, True, "done", 5.0, "h@L4", ""),
    ("P0", "q2", 0, "mmlu", True, True, "done", 5.0, "g@L4", ""),
    ("P0", "q2", 1, "mmlu", False, True, "failed_retrieval", 1.0, "g@L4", ""),
]


def test_accuracy_averaged_over_orderings_and_failures_counted():
    acc = accuracy_table(frame(ROWS)).set_index("label")
    assert acc.loc["P", "acc_ord0"] == 1.0 and acc.loc["P", "acc_ord1"] == 0.5
    assert acc.loc["P", "accuracy_avg"] == 0.75
    assert acc.loc["P0", "accuracy_avg"] == 0.25
    assert acc.loc["P0", "parse_failures"] == 1 and acc.loc["P0", "retrieval_failures"] == 1


def test_winloss_and_paired():
    df = frame(ROWS)
    wl = winloss(df, "P", "P0")
    assert wl == {"pairs": 4, "P_wins": 2, "P0_wins": 0, "both_correct": 1, "both_wrong": 1}
    pdiff = paired_diff(df, "P0", "P").iloc[0]
    assert pdiff["acc_diff"] == -0.5 and pdiff["latency_diff_mean"] == 1.5


def test_shared_retrieval_check():
    df = frame(ROWS)
    assert shared_retrieval_check(df)["passed"]
    bad = frame(ROWS[:-1] + [("P0", "q2", 1, "mmlu", False, True, "done", 1.0, "x@L4", "")])
    assert not shared_retrieval_check(bad)["passed"]
