from collections import Counter
import itertools
import json
import random

import pytest

from diarization_der import der, maximum_assignment
import quality_evaluation as q


def turns(*items):
    return [{"start": a, "end": b, "speaker": label} for a, b, label in items]


@pytest.mark.parametrize(("ref", "hyp", "uem", "expected"), [
    ([(0, 2, "A")], [(0, 2, "A")], [[0, 2]], (0, 0, 0, 2, 0)),
    ([(0, 1, "A"), (1, 2, "B")], [(0, 1, "B"), (1, 2, "A")], [[0, 2]], (0, 0, 0, 2, 0)),
    ([(0, 2, "A")], [(1, 2, "X")], [[0, 2]], (1, 0, 0, 2, 0.5)),
    ([(0, 1, "A")], [(0, 2, "X")], [[0, 2]], (0, 1, 0, 1, 1)),
    ([(0, 2, "A"), (2, 4, "B")], [(0, 3, "X"), (3, 4, "Y")], [[0, 4]], (0, 0, 1, 4, 0.25)),
    ([(0, 2, "A"), (1, 2, "B")], [(0, 2, "X"), (1, 2, "Y")], [[0, 2]], (0, 0, 0, 3, 0)),
    ([(0, 2, "A")], [(0, 2, "X"), (1, 2, "Y")], [[0, 2]], (0, 1, 0, 2, 0.5)),
    ([(0, 2, "A"), (1, 2, "B")], [(0, 2, "X")], [[0, 2]], (1, 0, 0, 3, 1/3)),
    ([(0, 2, "A")], [], [[0, 2]], (2, 0, 0, 2, 1)),
    ([], [], [[0, 2]], (0, 0, 0, 0, None)),
    ([], [(0, 2, "X")], [[0, 2]], (0, 2, 0, 0, None)),
    ([(0, 1, "A")], [(0, 3, "X")], [[0, 3]], (0, 2, 0, 1, 2)),
    ([(0, 9, "A")], [(1, 3, "X"), (5, 6, "X")], [[1, 2], [4, 6]], (1, 0, 0, 3, 1/3)),
    ([(0, 3, "A"), (1, 2, "A"), (0, 3, "A")], [(0, 3, "X")], [[0, 3]], (0, 0, 0, 3, 0)),
    ([(1, 2, "A"), (0, 1, "A")], [(1, 2, "Y"), (0, 1, "X")], [[0, 2]], (0, 0, 1, 2, 0.5)),
    ([(0.1234, 0.1235, "A")], [], [[0.1234, 0.1235]], (0.0001, 0, 0, 0.0001, 1)),
])
def test_precomputed_cases(ref, hyp, uem, expected):
    result = der(turns(*ref), turns(*hyp), uem)
    actual = tuple(result[k] for k in ("MISS", "FA", "CONF", "TOTAL", "value"))
    assert actual[:4] == expected[:4]
    assert actual[4] == expected[4]
    assert result["denominator"] == expected[3]
    assert result["numerator"] == pytest.approx(sum(expected[:3]), abs=1e-12)
    assert result["status"] == ("EVALUATED" if expected[3] else "NOT_EVALUABLE")


def brute_assignments(rows, cols):
    if rows <= cols:
        return [list(enumerate(p)) for p in itertools.permutations(range(cols), rows)]
    return [list(zip(p, range(cols))) for p in itertools.permutations(range(rows), cols)]


def test_assignment_against_full_enumeration():
    randomizer = random.Random(4719)
    matrices = [[[9, 8], [8, 0]], [[0, 0]], [[], []], []]
    assert maximum_assignment(matrices[0]) == [(0, 1), (1, 0)]
    matrices.extend([[randomizer.randrange(7) for _ in range(m)] for _ in range(n)]
                    for n in range(1, 6) for m in range(1, 6) for _ in range(12))
    for matrix in matrices:
        pairs = maximum_assignment(matrix)
        assert pairs == maximum_assignment(matrix)
        assert len({i for i, _ in pairs}) == len({j for _, j in pairs}) == len(pairs)
        candidates = brute_assignments(len(matrix), len(matrix[0]) if matrix else 0)
        cost = lambda assignment: sum(matrix[i][j] for i, j in assignment)
        assert cost(pairs) == max(map(cost, candidates))


def grid_oracle(ref, hyp, uem):
    def active(rows, t):
        return {r["speaker"] for r in rows if r["start"] <= t < r["end"]}
    cells = [(active(ref, t), active(hyp, t)) for a, b in uem for t in range(a, b)]
    r_labels, h_labels = (sorted(set().union(*(c[i] for c in cells))) for i in range(2))
    conf = []
    for assignment in brute_assignments(len(r_labels), len(h_labels)):
        pair_labels = [(r_labels[i], h_labels[j]) for i, j in assignment]
        errors = []
        for r, h in cells:
            capacity = min(len(r), len(h))
            error = capacity - sum(p in r and c in h for p, c in pair_labels)
            assert 0 <= error <= capacity
            errors.append(error)
        conf.append(sum(errors))
    miss = sum(max(0, len(r)-len(h)) for r, h in cells)
    fa = sum(max(0, len(h)-len(r)) for r, h in cells)
    total = sum(len(r) for r, _ in cells)
    return miss, fa, min(conf), total


def test_event_sweep_against_grid_and_invariants():
    rng = random.Random(579)
    uem = [[0, 3], [4, 7]]
    for _ in range(160):
        def generate(prefix):
            return turns(*[(a, rng.randint(a+1, 9), prefix + str(rng.randrange(4)))
                           for a in (rng.randrange(8) for _ in range(rng.randrange(10)))])
        ref, hyp = generate("H"), generate("S")
        keys = ("MISS", "FA", "CONF", "TOTAL", "value")
        expected = grid_oracle(ref, hyp, uem)
        actual = der(ref, hyp, uem)
        assert tuple(actual[k] for k in keys[:4]) == expected
        assert actual["value"] == (sum(expected[:3])/expected[3] if expected[3] else None)
        assert min(expected) >= 0 and expected[0] + expected[2] <= expected[3]
        renamed = [{**x, "speaker": "z" + x["speaker"][::-1]} for x in hyp]
        changed_ref = list(reversed(ref + ref)) + turns((9, 20, "outside"))
        assert tuple(der(changed_ref, renamed, uem)[k] for k in keys) == tuple(actual[k] for k in keys)
        split = []
        for row in hyp:
            begin, end, label = row["start"], row["end"], row["speaker"]
            middle = (begin + end) / 2
            split.extend(turns((begin, middle, label), (middle, end, label)))
        assert tuple(der(ref, split, uem)[k] for k in keys) == tuple(actual[k] for k in keys)


@pytest.mark.parametrize("item", [(True, 1, "A"), (0, float("inf"), "A"), (0, float("nan"), "A"),
    (1, 0, "A"), (-1, 2, "A"), (0, 2, " "), (0, 2, "UNKNOWN"), (0, 2, None)])
def test_bad_intervals_and_speakers(item):
    with pytest.raises(ValueError):
        der(turns(item), [], [[0, 2]])


@pytest.mark.parametrize("uem", [[], [[0, 2], [1, 3]], [[2, 3], [0, 2]], [[False, 1]], [3]])
def test_bad_uem(uem):
    with pytest.raises(ValueError, match="UEM"):
        der([], [], uem)


@pytest.fixture
def saved(tmp_path):
    recording = tmp_path / "demo.wav"
    recording.write_bytes(b"synthetic recording fingerprint")
    sha = q.fingerprint(recording)["sha256"]
    ref = {"revision_id": "test1", "recording_sha256": sha, "speaker_timeline_verified": True,
           "speaker_turns": turns((0, 2, "A")), "uem_verified": True, "uem": [[0, 3]]}
    hyp = {"source": recording.name, "recording_sha256": sha, "segments": [],
           "diarization": turns((0, 3, "X")), "exclusive_diarization": []}
    return ref, hyp, recording


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(("edit", "reason"), [
    ("verified", "NO_COMPLETE_VERIFIED_HUMAN_SPEAKER_TIMELINE"),
    ("absent", "NO_COMPLETE_VERIFIED_HUMAN_SPEAKER_TIMELINE"),
    ("hash", "SHARED_RECORDING_IDENTITY_NOT_VERIFIED"),
    ("revision", "MISSING_REFERENCE_REVISION"),
    ("outside", "UEM_OUTSIDE_RECORDING"),
    ("conflict", "REFERENCE_CONFLICT"),
])
def test_real_input_admission(saved, edit, reason):
    ref, hyp, recording = saved
    if edit == "verified":
        ref["speaker_timeline_verified"] = False
    elif edit == "absent":
        del ref["speaker_turns"]
    elif edit == "hash":
        hyp["recording_sha256"] = "0"*64
    elif edit == "revision":
        del ref["revision_id"]
    elif edit == "outside":
        ref["recording_duration"] = 2
    else:
        ref["windows"] = {}
    root = recording.parent
    result = q.build_report(write_json(root/"ref.json", ref), write_json(root/"hyp.json", hyp),
                            recording_path=recording)["diarization"]
    assert reason in result["reasons"]
    assert result["DER"]["value"] is None


def test_regular_and_confirmed_silence(saved):
    ref, hyp, recording = saved
    root = recording.parent
    rh, hh = write_json(root/"ref.json", ref), write_json(root/"hyp.json", hyp)
    scored = q.build_report(rh, hh)["diarization"]["DER"]
    assert scored["value"] == 0.5 and scored["MISS"] == 0 and scored["FA"] == 1
    assert scored["mapping"] == [{"reference": "A", "hypothesis": "X", "overlap_seconds": 2}]
    ref["speaker_turns"] = []
    result = q.build_report(write_json(rh, ref), hh)["diarization"]["DER"]
    assert (result["value"], result["FA"], result["TOTAL"]) == (None, 3, 0)


def test_manifest_and_export_identity(saved):
    ref, hyp, recording = saved
    root = recording.parent
    sha = hyp.pop("recording_sha256")
    rh, hh = write_json(root/"ref.json", ref), write_json(root/"hyp.json", hyp)
    export = {"sha256": q.fingerprint(hh)["sha256"]}
    report = {"completed": True, "source": recording.name, "checks": {"exports": {"json": export}}}
    write_json(root/"report.json", report)
    hashes = {f"inputs/{recording.name}": sha}
    manifest = write_json(root/"manifest.json", {"completed": True, "critical_hashes_before": hashes,
        "critical_hashes_after": hashes, "cases": {"demo": {"completed": True,
            "latest_report": "report.json", "attempts": ["report.json"]}}})
    assert q.build_report(rh, hh)["diarization"]["status"] == "NOT_EVALUABLE"
    result = q.build_report(rh, hh, recording_path=recording, der_manifest_path=manifest)["diarization"]["DER"]
    assert result["value"] == 0.5 and result["sources"]["baseline_report"]["sha256"]
    write_json(hh, {**hyp, "extra": True})
    with pytest.raises(q.InputError, match="cannot bind"):
        q.build_report(rh, hh, recording_path=recording, der_manifest_path=manifest)
    write_json(hh, hyp)
    recording.write_bytes(b"other recording")
    with pytest.raises(q.InputError, match="cannot bind"):
        q.build_report(rh, hh, recording_path=recording, der_manifest_path=manifest)


@pytest.mark.parametrize("protocol", [
    {"collar": 0.25}, {"collar": False}, {"collar": float("nan")}, {"include_overlap": False}])
def test_protocol_rejects_unsupported_inputs(saved, protocol):
    with pytest.raises(ValueError, match="collar=0"):
        der([], [], [[0, 1]], **protocol)
    with pytest.raises(ValueError, match="collar=0"):
        q.build_report(saved[2], saved[2], **protocol)
