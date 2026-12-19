from itertools import product
from fractions import Fraction

from quality_evaluation import alignment
from veche_metrics import compact_alignment, optimal_options, text_score
from veche_diagnostics import retain, tokens


def test_compact_trace_matches_existing_algorithm():
    sequences = [p for n in range(4) for p in product("ab", repeat=n)]
    for ref, hyp in product(sequences, repeat=2):
        assert compact_alignment(ref, hyp) == alignment(list(ref), list(hyp))


def test_full_cer_crosses_resource_limit_without_truncation():
    reference = "а" * 1001
    hypothesis = "а" * 1000 + "б"
    score = text_score(reference, hypothesis)["CER"]
    assert score["matrix_cells"] > 1_000_000 and score["denominator"] == 1001
    assert (score["S"],score["D"],score["I"]) == (1,0,0)
    assert score["algorithm"].startswith("exact")


def test_genuinely_ambiguous_repeated_word_options():
    assert optimal_options(["ага","ага"],["ага"]) == [
        [("D",None),("M",0)],[("D",None),("M",0)]]
    assert optimal_options(["a","b"],["a","c"]) == [[("M",0)],[("S",1)]]


def test_vad_counts_only_intersections_at_exact_boundaries():
    chunks = [{"start": 2,"end": 5},{"start": 7,"end": 10}]
    assert retain(chunks, Fraction(9,2), 8) == Fraction(3,2)


def test_word_metadata_does_not_replace_raw_text():
    model = [{"text":"Да, да.", "words":[{"word":"Да","start":1,"end":2}]}]
    assert tokens(model) == [{"token":"да","segment_index":0,"word":None}] * 2
