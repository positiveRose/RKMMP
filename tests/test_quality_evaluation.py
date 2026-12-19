"""Expected answers fixed by hand; synthetic data are NOT model-quality claims."""
import copy
import itertools
import json
from pathlib import Path

import pytest

import quality_evaluation as q


@pytest.mark.parametrize("r,h,s,d,i,n", [
    ("а б в", "а б в", 0, 0, 0, 3),
    ("а б в", "а г в", 1, 0, 0, 3),
    ("а б в", "а в", 0, 1, 0, 3),
    ("а б в", "а г б в", 0, 0, 1, 3),
    ("а б в г д", "а х в д е", 3, 0, 0, 5),  # Equal-cost alternatives; S wins.
    ("а б в г д е ж з и", "а х в д е ж з и я", 1, 1, 1, 9),
    ("эхо эхо", "эхо", 0, 1, 0, 2),
    ("эхо", "эхо эхо", 0, 0, 1, 1),
    ("а б", "", 0, 2, 0, 2),
    ("а", "б в г", 1, 0, 2, 1),  # WER = 3, not clamped.
    ("а б", "б а", 2, 0, 0, 2),  # Ambiguous optimum; chosen substitutions.
    ("", "а б", 0, 0, 2, 0),
    ("", "", 0, 0, 0, 0),
    ("Ну, да!", "ну да", 0, 0, 0, 2),
    ("как-то", "как то", 1, 0, 1, 1),
    ("два", "2", 1, 0, 0, 1),
    ("чё Фикус", "что Кактус", 2, 0, 0, 2),
])
def test_hand_calculated_wer(r, h, s, d, i, n):
    result = q.text_metrics(r, h)["WER"]
    assert (result["S"], result["D"], result["I"], result["denominator"]) == (s, d, i, n)
    assert result["numerator"] == s+d+i
    assert result["value"] == ((s+d+i)/n if n else None)
    assert result["status"] == ("EVALUATED" if n else "NOT_EVALUABLE")


@pytest.mark.parametrize("r,h,s,d,i,n", [
    ("кот", "кот", 0, 0, 0, 3), ("кот", "кит", 1, 0, 0, 3),
    ("кот", "кт", 0, 1, 0, 3), ("кот", "крот", 0, 0, 1, 3),
    ("а б", "аб", 0, 0, 0, 2), ("как-то", "как то", 0, 1, 0, 6),
    ("ё", "е", 1, 0, 0, 1), ("а", "бвг", 1, 0, 2, 1),
    ("", "я", 0, 0, 1, 0),
])
def test_hand_calculated_cer(r, h, s, d, i, n):
    result = q.text_metrics(r, h)["CER"]
    assert (result["S"], result["D"], result["I"], result["denominator"]) == (s, d, i, n)
    assert result["value"] == ((s+d+i)/n if n else None)


@pytest.mark.parametrize("source,expected", [
    ("  Ну,\tДА!  ", "ну да"), ("как‐то как‑то", "как-то как-то"),
    ("А—Б / В", "а б в"), ("а - б", "а б"), ("2-два", "2-два"),
    ("Ё Е", "ё е"), ("е\u0308", "ё"), ("чё эхо Фикус 2", "чё эхо фикус 2"),
    ("а+б", "а+б"), ("a_b", "a b"),
])
def test_normalization(source, expected):
    assert q.normalize(source) == expected
    assert q.normalize(expected) == expected


def test_ambiguity_and_repeatability():
    for r, h in [("а б", "б а"), ("эхо эхо", "эхо")]:
        result = q.text_metrics(r, h)
        assert result["WER"]["optimal_alignment_ambiguous"] is True
        assert result == q.text_metrics(r, h)
    trace = q.text_metrics("эхо эхо", "эхо")["WER"]["alignment"]
    assert [x["op"] for x in trace] == ["D", "M"]
    assert [x["reference_index"] for x in trace] == [0, 1]


def test_small_binary_sequences_against_independent_recursive_oracle():
    # Exhaustive enumeration of all edit paths is independent of the DP table.
    def oracle(r, h):
        if not r or not h:
            return len(r)+len(h)
        return min((r[0] != h[0]) + oracle(r[1:], h[1:]),
                   1 + oracle(r[1:], h), 1 + oracle(r, h[1:]))
    sequences = [list(x) for n in range(4) for x in itertools.product("ab", repeat=n)]
    for r in sequences:
        for h in sequences:
            score = q.alignment(r, h)
            assert score["numerator"] == oracle(r, h)
            trace = score["alignment"]
            assert [x["reference"] for x in trace if x["op"] != "I"] == r
            assert [x["hypothesis"] for x in trace if x["op"] != "D"] == h
            assert score["S"]+score["D"] == len(r)-sum(x["op"] == "M" for x in trace)


@pytest.mark.parametrize("text", ["[неразборчиво]", "да [неопределённое слово] нет"])
def test_uncertain_text_is_not_deleted(text):
    assert q.text_metrics(text, "да нет")["status"] == "NOT_EVALUABLE"
    assert q.text_metrics("да нет", text)["status"] == "NOT_EVALUABLE"


def test_resource_guard_does_not_silently_approximate(monkeypatch):
    monkeypatch.setattr(q, "LIMIT", 10)
    result = q.text_metrics("длинно", "длинно")
    assert result["status"] == "NOT_EVALUABLE"
    assert result["CER"]["reason"] == "ALIGNMENT_RESOURCE_LIMIT"
    assert result["CER"]["value"] is None


@pytest.fixture
def scoped():
    reference = {"recording_sha256": "audio", "recording_duration": 10,
                 "evaluation_units": [{"id": "u1", "text": "да нет", "text_verified": True,
                                       "text_complete": True, "boundaries_verified": True,
                                       "exact_start": 2, "exact_end": 4}]}
    hypothesis = {"segments": [{"text": "да свет", "start": 2, "end": 4}]}
    scope = {"reference_sha256": "r", "hypothesis_sha256": "h", "recording_sha256": "audio",
             "unit_id": "u1", "reviewer": "human", "evidence": "listened independently",
             "correspondence_verified": True, "hypothesis_complete_for_unit": True,
             "hypothesis_segment_indices": [0]}
    return reference, hypothesis, scope, {"reference_sha256": "r", "hypothesis_sha256": "h"}


def test_verified_scope_and_coverage(scoped):
    result = q.evaluate_scope(*scoped)
    assert result["WER"]["value"] == 0.5
    assert (result["WER"]["S"], result["WER"]["D"], result["WER"]["I"]) == (1, 0, 0)
    assert result["coverage"]["fraction"] == 0.2
    assert result["coverage"]["not_evaluated_seconds"] == 8
    assert result["reference_unit"]["text"] == "да нет"
    assert result["selected_hypothesis"][0]["text"] == "да свет"


@pytest.mark.parametrize("field,value,expected", [
    ("text_verified", False, "INCOMPLETE_OR_UNVERIFIED_REFERENCE"),
    ("text_complete", False, "INCOMPLETE_OR_UNVERIFIED_REFERENCE"),
    ("boundaries_verified", False, "NO_EXACT_HUMAN_BOUNDARIES"),
    ("exact_start", None, "NO_EXACT_HUMAN_BOUNDARIES"),
    ("exact_end", 2, "NO_EXACT_HUMAN_BOUNDARIES"),
    ("uncertain_spans", [{"text": "unknown"}], "UNCERTAIN_SPAN"),
    ("text", "да [неразборчиво]", "UNCERTAIN_SPAN"),
])
def test_partial_reference_refusal(scoped, field, value, expected):
    scoped[0]["evaluation_units"][0][field] = value
    result = q.evaluate_scope(*scoped)
    assert result["reason"].startswith(expected)
    assert result["value"] is None


@pytest.mark.parametrize("field,value", [
    ("reference_sha256", "changed"), ("hypothesis_sha256", "changed"),
    ("reviewer", ""), ("evidence", ""), ("correspondence_verified", False),
    ("hypothesis_complete_for_unit", False), ("recording_sha256", "different"),
])
def test_scope_provenance_required(scoped, field, value):
    scoped[2][field] = value
    assert q.evaluate_scope(*scoped)["status"] in ("NOT_EVALUABLE", "NEEDS_REVIEW")


def test_legacy_reference_never_scored_against_whole_recording(scoped):
    assert q.evaluate_scope(scoped[0], scoped[1], None, scoped[3])["value"] is None
    scoped[0]["evaluation_units"] = []
    assert q.evaluate_scope(*scoped)["reason"] == "VERIFIED_UNIT_NOT_FOUND_OR_DUPLICATE"


def test_empty_hypothesis_requires_verified_absence(scoped):
    scoped[2]["hypothesis_segment_indices"] = []
    assert q.evaluate_scope(*scoped)["status"] == "NEEDS_REVIEW"
    scoped[2]["absence_verified"] = True
    result = q.evaluate_scope(*scoped)["WER"]
    assert (result["S"], result["D"], result["I"], result["value"]) == (0, 2, 0, 1)


def test_unknown_duration_is_not_guessed(scoped):
    del scoped[0]["recording_duration"]
    assert q.evaluate_scope(*scoped)["coverage"]["fraction"] is None


@pytest.mark.parametrize("indices", [[0, 0], [-1], [True], [3], "0"])
def test_invalid_indices(scoped, indices):
    scoped[2]["hypothesis_segment_indices"] = indices
    with pytest.raises(q.InputError):
        q.evaluate_scope(*scoped)


@pytest.fixture
def event():
    return {"text": "Эхо", "speaker": "H1", "text_verified": True,
            "boundaries_verified": True, "exact_start": 2, "exact_end": 3,
            "review": {"reviewer": "human", "evidence": "audio and archived result checked"}}


def test_short_reply_same_word_without_human_times_is_not_found(event):
    del event["exact_start"]
    result = q.short_reply(event, [{"text": "эхо", "start": 2, "end": 3, "speaker": "SPEAKER_00"}])
    assert result["status"] == "INSUFFICIENT_DATA"
    assert len(result["candidates"]) == 1
    assert result["speaker_assignment"]["value"] is None


def test_short_reply_requires_review_even_with_exact_times(event):
    assert q.short_reply(event, [{"text": "эхо", "start": 2, "end": 3}])["status"] == "INSUFFICIENT_DATA"


def test_short_reply_found(event):
    event["review"].update(matched_segment_indices=[0], correspondence_verified=True)
    assert q.short_reply(event, [{"text": "эхо", "start": 2, "end": 3}])["status"] == "CONFIRMED_FOUND"


def test_short_reply_missing_and_similar_elsewhere(event):
    event["review"]["absence_verified"] = True
    assert q.short_reply(event, [])["status"] == "CONFIRMED_MISSING"
    r = q.short_reply(event, [{"text": "эхо", "start": 8, "end": 9}])
    assert r["status"] == "SIMILAR_ELSEWHERE" and r["target_missing"] is True


def test_conflicting_reply_review_not_accepted(event):
    event["review"].update(absence_verified=True, matched_segment_indices=[0], correspondence_verified=True)
    assert q.short_reply(event, [{"text": "эхо", "start": 2, "end": 3}])["status"] == "INSUFFICIENT_DATA"


def test_absent_speaker_map_never_inferred_from_content():
    result = q.diarization_readiness({}, {"diarization": []})
    assert result["assignment_mapping"] is None
    assert result["assignment_status"] == "NEEDS_REVIEW"
    assert result["DER"]["value"] is None
    assert result["status"] == "NOT_EVALUABLE"


def test_readiness_not_der_calculation():
    ref = {"recording_sha256": "a", "speaker_timeline_verified": True,
           "speaker_turns": [{"start": 0, "end": 1, "speaker": "H1"}],
           "uem_verified": True, "uem": [[0, 1]]}
    hyp = {"recording_sha256": "a", "diarization": [{"start": 0, "end": 1, "speaker": "SPEAKER_00"}]}
    assert q.diarization_readiness(ref, hyp)["status"] == "READY_FOR_FUTURE_SCORER"
    assert q.diarization_readiness(ref, hyp)["DER"]["value"] is None
    ref["uem"] = [[1, 0]]
    assert q.diarization_readiness(ref, hyp)["status"] == "NOT_EVALUABLE"


@pytest.mark.parametrize("speaker", ["H1", "H2"])
def test_structural_audit_has_no_recording_specific_speaker(speaker):
    ref = {"windows": [{"utterances": [{"text": "Запустим датчик?", "speaker": speaker}]}]}
    audit = q.reference_audit(ref)
    assert audit["conflicts"] == []
    assert audit["assertions"][0]["speaker"] == speaker


@pytest.mark.parametrize("historical,speakers", [
    (True, ["H1", None, None, "H1", None, None]),
    (False, ["H1", "H2", "H1", "H2", "H1", "H1"]),
])
def test_saved_revision_keeps_its_own_human_assertions(historical, speakers, tmp_path):
    recording = "synthetic-meeting.wav"
    hypothesis = write_json(tmp_path / "hypothesis.json", {"recording": recording, "segments": []})
    target = tmp_path / ("archived" if historical else "revised")
    target.mkdir()
    revision = target.name
    window_index = 0
    window = {"sequence": [
        {"text": f"Тестовая реплика {index}", "speaker": speaker}
        for index, speaker in enumerate(speakers)
    ]}
    reference = {"revision_id": revision, "recording": recording, "windows": [window]}
    item = {"id": 2, "annotation_revision": revision, "recording": recording,
            "confirmed_human_annotations": [window]}
    rp = write_json(target / "ref.json", reference)
    ip = write_json(target / "index.json", {"human_reference": reference, "items": [item]})
    card = write_json(target / "card.json", item)
    report = q.build_report(rp, hypothesis, review_index_path=ip, review_item_path=card)
    audit = report["reference_audit"]
    assert audit["status"] == "NEEDS_REVIEW"
    assert audit["conflicts"] == []
    assert [a["speaker"] for a in audit["assertions"]
            if a["path"].startswith(f"/windows/{window_index}/sequence/")] == speakers
    assert report["text_evaluation"]["status"] == "NOT_EVALUABLE"
    assert report["text_evaluation"]["reason"].startswith("NO_VERIFIED_SCOPE")
    assert report["text_evaluation"]["value"] is None
    assert report["diarization"]["assignment_mapping"] is None
    assert report["diarization"]["DER"]["value"] is None


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return path


def test_saved_json_integration_and_no_mutation(tmp_path, scoped):
    ref, hyp, scope, _ = scoped
    rp = write_json(tmp_path/"reference.json", ref)
    hp = write_json(tmp_path/"hypothesis.json", hyp)
    scope.update(reference_sha256=q.fingerprint(rp)["sha256"], hypothesis_sha256=q.fingerprint(hp)["sha256"])
    sp = write_json(tmp_path/"scope.json", scope)
    before = rp.read_bytes(), hp.read_bytes()
    report = q.build_report(rp, hp, sp)
    assert report["text_evaluation"]["WER"]["value"] == 0.5
    assert report == q.build_report(rp, hp, sp)
    assert before == (rp.read_bytes(), hp.read_bytes())
    assert report["inputs"]["scope"]["sha256"]


def test_cli_input_error_and_no_overwrite(tmp_path):
    malformed = tmp_path/"bad.json"
    malformed.write_text('{"segments":', encoding="utf-8")
    out = tmp_path/"report.json"
    args = ["--reference", str(malformed), "--hypothesis", str(malformed), "--out", str(out)]
    assert q.main(args) == 2
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "INPUT_ERROR"
    before = out.read_bytes()
    assert q.main(args) == 2
    assert out.read_bytes() == before


@pytest.mark.parametrize("content", ['{"a": 1, "a": 2}', '{"a": NaN}', '{"a": 1e400}', '[]'])
def test_strict_json(tmp_path, content):
    path = tmp_path/"bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(q.InputError):
        q.load(path)


def test_audit_damage_does_not_claim_verified_text():
    ref = {"human_turns": [{"speaker": "A", "text": "?????"}]}
    audit = q.reference_audit(ref)
    assert audit["status"] == "NEEDS_REVIEW"
    assert audit["damaged_human_turn_indices"] == [0]
    assert audit["assertions"][0]["speaker"] == "A"


def test_audit_partial_interval_is_structural_conflict():
    audit = q.reference_audit({"windows": [{"utterances": [
        {"text": "да", "speaker": "H1", "exact_start": 1, "exact_end": None}]}]})
    assert audit["status"] == "CONFLICT"
    assert audit["conflicts"][0]["reason"] == "INVALID_OR_PARTIAL_HUMAN_INTERVAL"


@pytest.mark.parametrize("edit", ["unknown_speaker", "invalid_turn", "overlap_uem", "wrong_audio"])
def test_invalid_diarization_readiness(edit):
    ref = {"recording_sha256": "a", "speaker_timeline_verified": True,
           "speaker_turns": [{"start": 0, "end": 1, "speaker": "H1"}],
           "uem_verified": True, "uem": [[0, 1]]}
    hyp = {"recording_sha256": "a", "diarization": [{"start": 0, "end": 1, "speaker": "SPEAKER_00"}]}
    if edit == "unknown_speaker":
        ref["speaker_turns"][0]["speaker"] = "UNKNOWN"
    elif edit == "invalid_turn":
        hyp["diarization"][0]["end"] = 0
    elif edit == "overlap_uem":
        ref["uem"] = [[0, 1], [0.5, 2]]
    else:
        hyp["recording_sha256"] = "b"
    assert q.diarization_readiness(ref, hyp)["status"] == "NOT_EVALUABLE"


def test_index_conflict_blocks_numeric_score(tmp_path, scoped):
    ref, hyp, scope, _ = scoped
    rp = write_json(tmp_path/"r.json", ref)
    hp = write_json(tmp_path/"h.json", hyp)
    scope.update(reference_sha256=q.fingerprint(rp)["sha256"], hypothesis_sha256=q.fingerprint(hp)["sha256"])
    sp = write_json(tmp_path/"s.json", scope)
    ip = write_json(tmp_path/"index.json", {"human_reference": {"different": True}})
    report = q.build_report(rp, hp, sp, ip)
    assert report["text_evaluation"]["status"] == "NOT_EVALUABLE"
    assert report["reference_audit"]["conflicts"][0]["source_b"]["sha256"]


@pytest.mark.parametrize("change,reason", [
    ("embedded_revision", "REFERENCE_REVISION_MISMATCH"),
    ("embedded_speaker", "EMBEDDED_REFERENCE_CONFLICT"),
    ("indexed_annotation", "WINDOW_ASSERTION_CONFLICT"),
    ("item_revision", "REVIEW_ITEM_REVISION_MISMATCH"),
    ("item_speaker", "REVIEW_ITEM_CONFLICT"),
])
def test_revision_and_assertion_conflicts_gate_math(tmp_path, scoped, monkeypatch, change, reason):
    ref, hyp, scope, _ = scoped
    window = {"approximate_window_seconds": [2, 4], "sequence": [{"speaker": "H2", "text": "два"}]}
    ref.update(revision_id="v2", recording="test.wav", windows=[window])
    item = {"id": 2, "recording": "test.wav", "annotation_revision": "v2",
            "confirmed_human_annotations": [window]}
    index = copy.deepcopy({"human_reference": ref, "items": [item]})
    sidecar = copy.deepcopy(item)
    if change == "embedded_revision":
        index["human_reference"]["revision_id"] = "v1"
    elif change == "embedded_speaker":
        index["human_reference"]["windows"][0]["sequence"][0]["speaker"] = "H1"
    elif change == "indexed_annotation":
        index["items"][0] = copy.deepcopy(item)
        index["items"][0]["confirmed_human_annotations"][0]["sequence"][0]["speaker"] = "H1"
        sidecar = copy.deepcopy(index["items"][0])
    elif change == "item_revision":
        sidecar["annotation_revision"] = "v1"
    else:
        sidecar["confirmed_human_annotations"][0]["sequence"][0]["speaker"] = "H1"
    rp = write_json(tmp_path / "r.json", ref)
    hp = write_json(tmp_path / "h.json", hyp)
    scope.update(reference_sha256=q.fingerprint(rp)["sha256"], hypothesis_sha256=q.fingerprint(hp)["sha256"])
    sp = write_json(tmp_path / "s.json", scope)
    ip = write_json(tmp_path / "i.json", index)
    cp = write_json(tmp_path / "c.json", sidecar)
    monkeypatch.setattr(q, "text_metrics", lambda *_: pytest.fail("Audit conflict reached metric calculation"))
    report = q.build_report(rp, hp, sp, ip, cp)
    issue, = report["reference_audit"]["conflicts"]
    assert issue["reason"] == reason
    assert issue["source_a"]["sha256"] != issue["source_b"]["sha256"]
    assert report["text_evaluation"]["status"] == "NOT_EVALUABLE"
    assert report["text_evaluation"]["value"] is None


@pytest.mark.parametrize("reference,reason", [
    ({"windows": {}}, "EXPECTED_LIST"),
    ({"windows": [None]}, "EXPECTED_OBJECT"),
    ({"windows": [{}]}, "MISSING_WINDOW_ANNOTATIONS"),
    ({"windows": [{"sequence": [{"speaker": None}]}]}, "MISSING_OR_INVALID_HUMAN_TEXT"),
    ({"windows": [{"sequence": [{"text": "да"}]}]}, "INVALID_HUMAN_SPEAKER"),
    ({"human_speakers": {"A": "human"}, "human_turns": [{"text": "да", "speaker": "B"}]},
     "INVALID_HUMAN_SPEAKER"),
    ({"global_mapping_to_model_speakers": {"A": "S0", "B": "S0"}}, "INVALID_SPEAKER_MAP"),
    ({"evaluation_units": [{"id": "u", "text": "да"}]}, "EXPECTED_BOOLEAN"),
])
def test_structural_conflicts_report_missing_and_invalid_fields(reference, reason):
    audit = q.reference_audit(reference)
    assert audit["status"] == "CONFLICT"
    assert reason in [x["reason"] for x in audit["conflicts"]]


def test_unresolved_human_values_are_retained():
    unit = {"text": "да [слово]", "speaker": None, "exact_start": None, "exact_end": None,
            "uncertain_spans": [{"confirmed_variant": None}]}
    audit = q.reference_audit({"windows": [{"sequence": [unit]}]})
    assert audit["status"] == "NEEDS_REVIEW"
    assert {x["reason"] for x in audit["review_needed"]} == {
        "UNCERTAIN_HUMAN_TEXT", "UNRESOLVED_HUMAN_SPEAKER",
        "UNVERIFIED_HUMAN_BOUNDARIES", "UNCERTAIN_HUMAN_SPAN"}
    assert audit["assertions"][0] == {**unit, "path": "/windows/0/sequence/0"}


def test_group_assertions_must_agree_with_sequence():
    audit = q.reference_audit({"windows": [{
        "sequence": [{"text": "два", "speaker": "H2"}],
        "utterance_groups": [{"sequence_indices": [0], "text": "три", "speaker": "H1"}],
    }]})
    assert {x["reason"] for x in audit["conflicts"]} == {"GROUP_TEXT_CONFLICT", "GROUP_SPEAKER_CONFLICT"}


def test_cli_missing_input_reports_diagnostic(tmp_path):
    out = tmp_path/"report.json"
    assert q.main(["--reference", str(tmp_path/"missing"), "--hypothesis", str(tmp_path/"missing"),
                   "--out", str(out)]) == 2
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "INPUT_ERROR"


def test_ambiguous_replies_expose_all_alternatives(event):
    rows = [{"text": "эхо", "start": 2, "end": 3}, {"text": "эхо", "start": 8, "end": 9}]
    result = q.short_reply(event, rows)
    assert result["status"] == "INSUFFICIENT_DATA"
    assert [c["segment_index"] for c in result["candidates"]] == [0, 1]


def test_extreme_intervals_and_inconsistent_duration(scoped):
    for value in (True, float("nan"), float("inf"), 10**1000):
        assert not q.interval(0, value)
        scoped[0]["recording_duration"] = value
        assert q.evaluate_scope(*scoped)["reason"] == "INVALID_RECORDING_DURATION_OR_BOUNDARIES"
    scoped[0]["recording_duration"] = 1
    assert q.evaluate_scope(*scoped)["reason"] == "INVALID_RECORDING_DURATION_OR_BOUNDARIES"


def test_conflicting_scope_absence_is_refused(scoped):
    scoped[2]["absence_verified"] = True
    assert q.evaluate_scope(*scoped)["reason"] == "CONFLICTING_SCOPE_ABSENCE_AND_SELECTION"


def test_unknown_short_text_never_becomes_confirmed_reply(event):
    event["review"].update(matched_segment_indices=[0], correspondence_verified=True)
    event["text"] = "[неразборчиво]"
    assert q.short_reply(event, [{"text": "неразборчиво", "start": 2, "end": 3}])["status"] == "NEEDS_REVIEW"
    event["text"] = "Эхо"
    event["uncertain_spans"] = [{"confirmed_variant": None}]
    assert q.short_reply(event, [{"text": "эхо", "start": 2, "end": 3}])["status"] == "NEEDS_REVIEW"
