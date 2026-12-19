import itertools
import random
from functools import cache

import pytest

from speaker_cpwer import cpwer


def rows(*texts):
    return [{"start": i, "end": i + 1, "speaker": speaker, "text": text}
            for i, (speaker, text) in enumerate(texts)]


@pytest.mark.parametrize(("ref", "hyp", "components"), [
    ([("A", "раз два")], [("A", "раз два")], (0, 0, 0)),
    ([("A", "аз"), ("B", "буки")], [("B", "аз"), ("A", "буки")], (0, 0, 0)),
    ([("A", "аз"), ("B", "буки")], [("X", "аз буки")], (0, 1, 1)),
    ([("A", "раз два")], [("X", "раз")], (0, 1, 0)),
    ([("A", "раз")], [("X", "раз два")], (0, 0, 1)),
    ([("A", "раз")], [("X", "раз"), ("Y", "лишнее")], (0, 0, 1)),
    ([("A", "раз"), ("B", "два")], [("X", "раз")], (0, 1, 0)),
    ([("A", "раз")], [(None, "раз")], (0, 0, 0)),
    ([], [(None, "раз")], (0, 0, 1)),
    ([], [], (0, 0, 0)),
    ([("A", "раз")], [("X", "раз два три")], (0, 0, 2)),
])
def test_precomputed_cases(ref, hyp, components):
    result = cpwer(rows(*ref), rows(*hyp))
    assert tuple(result[op] for op in "SDI") == components
    n = sum(len(text.split()) for _, text in ref)
    assert result["denominator"] == n
    assert result["numerator"] == sum(components)
    assert result["value"] == (sum(components) / n if n else None)


def test_unknown_policy_without_word_loss():
    ref = rows(("A", "раз"), ("B", "два"))
    hyp = rows(("X", "раз"), (None, "два"))
    hyp[0]["uncertain"] = True
    standard = cpwer(ref, hyp)
    strict = cpwer(ref, hyp, unknown_policy="unmatched_insertions")
    assert standard["value"] == 0
    assert {(p["reference"], p["hypothesis"]) for p in standard["mapping"]} == {("A", "X"), ("B", "UNKNOWN")}
    assert strict["value"] == 1
    assert (strict["D"], strict["I"], strict["fixed_unknown_insertions"]) == (1, 1, 1)
    assert strict["hypothesis_word_count"] == standard["hypothesis_word_count"] == 2
    assert strict["hypothesis_stream_sizes"] == standard["hypothesis_stream_sizes"] == {"X": 1, "UNKNOWN": 1}


def test_ties_and_chronological_order():
    ref = rows(("A", "раз"), ("B", "раз"))
    hyp = rows(("X", "раз"), ("Y", "раз"))
    assert cpwer(ref, hyp)["value"] == 0
    assert cpwer(ref, hyp)["mapping"] == cpwer(ref[::-1], hyp[::-1])["mapping"]
    ref = rows(("A", "первая"), ("A", "вторая"))
    assert cpwer(ref[::-1], rows(("X", "первая вторая")))["value"] == 0


def test_greedy_counterexample():
    result = cpwer(rows(("A", "a b c"), ("B", "a b c d e f")),
                   rows(("X", "a b c d"), ("Y", "a")))
    assert result["cost_matrix"]["distances"] == [[1, 2], [2, 5]]
    assert result["numerator"] == 4


def distance(a, b):
    # Independent edit-distance recurrence memoized by suffix, with no production trace.
    @cache
    def solve(i, j):
        if i == len(a):
            return len(b) - j
        if j == len(b):
            return len(a) - i
        return min(1 + solve(i + 1, j), 1 + solve(i, j + 1),
                   (a[i] != b[j]) + solve(i + 1, j + 1))
    return solve(0, 0)


def test_against_exhaustive_assignments():
    rng = random.Random(11012)
    for _ in range(160):
        a, b = ([rng.choices("abc", k=rng.randint(1, 5)) for _ in range(rng.randrange(5))]
                for _ in range(2))
        ref = rows(*[(f"R{i}", " ".join(x)) for i, x in enumerate(a)])
        hyp = rows(*[(f"H{i}", " ".join(x)) for i, x in enumerate(b)])
        size = max(len(a), len(b))
        a += [[] for _ in range(size - len(a))]
        b += [[] for _ in range(size - len(b))]
        expected = min(sum(distance(x, y) for x, y in zip(a, order))
                       for order in itertools.permutations(b))
        result = cpwer(ref, hyp)
        assert result["numerator"] == expected
        assert result["hypothesis_word_count"] == sum(map(len, b))


@pytest.mark.parametrize("speaker", [None, "UNKNOWN", "", " X ", 1])
def test_reference_requires_explicit_valid_id(speaker):
    with pytest.raises(ValueError):
        cpwer(rows((speaker, "слово")), [])


def test_existing_resource_limit_propagates(monkeypatch):
    monkeypatch.setattr("quality_evaluation.LIMIT", 3)
    result = cpwer(rows(("R", "one")), rows(("H", "one")))
    assert result["status"] == "NOT_EVALUABLE" and result["numerator"] is None
