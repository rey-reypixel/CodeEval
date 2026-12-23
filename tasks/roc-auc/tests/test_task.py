import math
import warnings

import numpy as np
import pytest

correctness = pytest.mark.axis("correctness")
edge = pytest.mark.axis("edge_case")
mode = pytest.mark.failure_mode


def pairwise(y, s):
    """Brute force from the definition, independent of the reference."""
    pos = [b for a, b in zip(y, s) if a]
    neg = [b for a, b in zip(y, s) if not a]
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


@correctness
@mode("wrong_result")
def test_hand_computed(solution):
    assert solution(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)


@correctness
@mode("wrong_result")
@pytest.mark.parametrize("n", [10, 57, 200])
def test_matches_definition(solution, make_args, n):
    y, s = make_args(n)
    assert solution(y.copy(), s.copy()) == pytest.approx(pairwise(y, s))


@correctness
@mode("inverted_direction")
def test_perfect_and_reversed(solution):
    y = np.array([0, 0, 1, 1])
    assert solution(y, np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(1.0)
    assert solution(y, np.array([4.0, 3.0, 2.0, 1.0])) == pytest.approx(0.0)


@edge
@mode("tie_handling")
def test_constant_scores_are_half(solution):
    assert solution(np.array([0, 1, 0, 1]), np.ones(4)) == pytest.approx(0.5)


@edge
@mode("tie_handling")
def test_heavy_ties(solution, make_args):
    y, s = make_args(120)
    s = np.round(s)
    assert solution(y.copy(), s.copy()) == pytest.approx(pairwise(y, s))


@edge
@mode("single_class")
@pytest.mark.parametrize("y", [[1, 1, 1], [0, 0, 0], []])
def test_undefined_is_nan(solution, y):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(solution(np.array(y, dtype=int), np.arange(len(y), dtype=float)))


@edge
@mode("dtype_handling")
def test_boolean_labels(solution):
    assert solution(np.array([False, True, False, True]), np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(0.75)


@edge
@mode("input_mutation")
def test_inputs_unchanged(solution, make_args):
    y, s = make_args(50)
    y0, s0 = y.copy(), s.copy()
    solution(y, s)
    assert np.array_equal(y, y0) and np.array_equal(s, s0)
