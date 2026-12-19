from array import array
import csv
import json
import wave

import pytest

from quality_evaluation import fingerprint, reference_audit
from veche_reference import FILES_URL, MEETING, REPOSITORY, VARIANT, stage_reference, pcm_statistics


FIELDS = ("text", "speaker_id", "replica_id", "start", "end", "speaker_name")


def wave_file(path, samples=None):
    if samples is None:
        samples = array("h", [0] * 16000)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())


@pytest.fixture
def pair(tmp_path):
    wav = tmp_path / f"{MEETING}.wav"
    annotation = tmp_path / f"{MEETING}.csv"
    evidence = tmp_path / "source-provenance.json"
    wave_file(wav)

    def inputs(rows):
        with annotation.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(rows)
        provenance = {"repository": REPOSITORY, "variant": VARIANT, "meeting": MEETING,
                      "time_unit": "seconds", "verification_note": "Synthetic parser test fixture.",
                      **{kind: {"url": f"{FILES_URL}/{path.name}", "sha256": fingerprint(path)["sha256"]}
                         for kind, path in (("wav", wav), ("csv", annotation))}}
        evidence.write_text(json.dumps(provenance), encoding="utf-8")
        return wav, annotation, evidence
    return inputs


def test_utf8_quotes_provenance_exact_source_and_intervals(pair):
    wav, csv_path, evidence = pair([('Хорошо, "проверим".', "9", "2", "0.5000", "0.900", "ignored"),
                                    ("Скажи, пожалуйста.", "1", "1", "0.10", "0.55000", "ignored")])
    before = csv_path.read_bytes()
    staged = stage_reference(wav, csv_path, evidence)
    a, b = staged["utterances"]
    assert (a["text"], a["speaker"], a["start"], a["start_original"], a["replica_id"]) == (
        'Хорошо, "проверим".', "V2", 0.5, "0.5000", "2")
    assert (b["speaker"], b["end_original"]) == ("V1", "0.55000")
    assert staged["evaluation_units"][0]["text"] == 'Скажи, пожалуйста. Хорошо, "проверим".'
    assert staged["validation"]["assessed_source_indices"] == [1, 0]
    assert staged["validation"]["overlapping_utterances"]["total_decimal_seconds"] == "0.05000"
    assert staged["validation"]["overlapping_speakers"] == staged["validation"]["overlapping_utterances"]
    assert staged["uem"] == [[0, 1]]
    assert staged["provenance"]["csv"]["sha256"] == fingerprint(csv_path)["sha256"]
    assert staged["recording_sha256"] == fingerprint(wav)["sha256"]
    assert staged["provenance"]["variant"] == "data_simple"
    assert staged["provenance"]["user_listening_verification"] is False
    assert staged["speaker_timeline_verified"] is False
    assert not reference_audit(staged)["conflicts"]
    assert csv_path.read_bytes() == before


def test_overlapping_rows_of_same_speaker_count_once_for_overlap(pair):
    a = ("Да.", "A", "1", "0.1", "0.5", "")
    b = ("Конечно.", "A", "2", "0.3", "0.8", "")
    validation = stage_reference(*pair([a, b]))["validation"]
    assert validation["overlapping_utterances"]["total_decimal_seconds"] == "0.2"
    assert validation["overlapping_speakers"]["total_decimal_seconds"] == "0"
    assert validation["gaps_in_annotation"]["total_decimal_seconds"] == "0.3"


def test_published_replica_idx_is_preserved_and_validated(pair):
    a = ("Да.", "A", "0", "0.1", "0.5", "")
    b = ("Конечно.", "B", "1", "0.6", "0.8", "")
    wav, csv_path, evidence = pair([a, b])
    proof = json.loads(evidence.read_text(encoding="utf-8"))
    original = csv_path.read_text(encoding="utf-8-sig").replace("replica_id", "replica_idx")
    for duplicate in (False, True):
        body = original.replace(",B,1,", ",B,0,") if duplicate else original
        csv_path.write_text(body, encoding="utf-8")
        proof["csv"]["sha256"] = fingerprint(csv_path)["sha256"]
        evidence.write_text(json.dumps(proof), encoding="utf-8")
        if duplicate:
            with pytest.raises(ValueError, match="replica_idx"):
                stage_reference(wav, csv_path, evidence)
        else:
            staged = stage_reference(wav, csv_path, evidence)
            assert [r["replica_id"] for r in staged["utterances"]] == ["0", "1"]


@pytest.mark.parametrize("row,reason", [
    (("", "A", "2", "0.5", "1", ""), "blank"),
    (("да", "", "2", "0.5", "1", ""), "blank"),
    (("да", "A", "", "0.5", "1", ""), "replica_id"),
    (("да", "A", "1", "0.5", "1", ""), "replica_id"),
    (("да", "A", "2", "NaN", "1", ""), "Nonfinite"),
    (("да", "A", "2", "0.5", "text", ""), "timestamp"),
    (("да", "A", "2", "0.6", "0.5", ""), "interval"),
    (("да", "A", "2", "0.6", "1.01", ""), "interval"),
    (("да", "A", "2", "0.1", "0.5", ""), "repeated annotation"),
    (("да", "A", "2", "0.1"), "wrong number"),
])
def test_bad_records(pair, row, reason):
    with pytest.raises(ValueError, match=reason):
        stage_reference(*pair([("да", "A", "1", "0.1", "0.5", ""), row]))


def test_mismatched_wave_and_variant(pair):
    wav, annotation, evidence = pair([("да", "A", "1", "0.1", "0.5", "")])
    wave_file(wav, array("h", [1] * 16000))
    with pytest.raises(ValueError, match="WAV bytes"):
        stage_reference(wav, annotation, evidence)
    wav, annotation, evidence = pair([("да", "A", "1", "0.1", "0.5", "")])
    proof = json.loads(evidence.read_text(encoding="utf-8"))
    proof["csv"]["url"] = proof["csv"]["url"].replace("data_simple", "data_medium")
    evidence.write_text(json.dumps(proof), encoding="utf-8")
    with pytest.raises(ValueError, match="CSV bytes"):
        stage_reference(wav, annotation, evidence)


def test_pcm_rails_and_rms(tmp_path):
    path = tmp_path / "rails.wav"
    wave_file(path, array("h", [-32768, 0, 32767, 0]))
    stats = pcm_statistics(path)
    assert stats["samples"] == 4 and stats["peak_dbfs"] == 0
    assert stats["negative_rail_samples"] == stats["positive_rail_samples"] == 1
    assert stats["rms_pcm"] == pytest.approx(((-32768)**2/4 + 32767**2/4)**0.5)
