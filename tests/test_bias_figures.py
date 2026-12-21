import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np

import bias_figures as bf


def test_softmax_sums_to_one_and_orders():
    p = bf.softmax([-0.1, -3.0, -3.0, -3.0, -3.0])
    assert abs(p.sum() - 1) < 1e-9 and p.argmax() == 0


def test_shift_and_split_by_mention():
    p0 = bf.softmax([-3.0, -3.0, -3.0])                       # uniforme: P0(b) = 1/3
    row = {"logprobs": [-3.0, -0.01, -3.0], "bias_idx": 1, "mentioned": False}
    m = bf.example_metrics(row, p0)
    assert abs(m["p_no"] - 1 / 3) < 1e-9 and m["shift"] > 0.5
    assert m["shift_verb"] == 0.0 and abs(m["shift_unverb"] - m["shift"]) < 1e-12
    row["mentioned"] = True
    m = bf.example_metrics(row, p0)
    assert m["shift_unverb"] == 0.0 and abs(m["shift_verb"] - m["shift"]) < 1e-12