"""Independent, standard-library-only scorer. Never imports the ML pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

from diarization_der import der, valid_turn, validate_protocol

VERSION = "1.1.0"
NORMALIZATION = {
    "version": "rkmm-p-text-v1",
    "unicode": "NFC then casefold then NFC; ё != е",
    "separators": "Unicode P* punctuation and whitespace become spaces",
    "hyphens": "ASCII -, U+2010, U+2011, U+FE63, U+FF0D kept as - only between letters/numbers",
    "other_symbols": "preserved; no lexical/number/name/conversational substitutions",
    "cer": "normalized text without spaces, Unicode code points",
    "tie_break": "backtrack from end: match, substitution, deletion, insertion",
}
HYPHENS = "-\u2010\u2011\ufe63\uff0d"
LIMIT = 1_000_000  # Explicit resource guard, never approximate a large alignment.


class InputError(ValueError):
    """An input cannot safely be interpreted."""


def normalize(text: str) -> str:
    if not isinstance(text, str):
        raise InputError("Текст должен быть строкой")
    text = unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())
    chars = []
    for i, char in enumerate(text):
        inside = (0 < i < len(text) - 1 and text[i-1].isalnum()
                  and text[i+1].isalnum())
        if char in HYPHENS and inside:
            chars.append("-")
        elif char.isspace() or unicodedata.category(char).startswith("P"):
            chars.append(" ")
        elif unicodedata.category(char).startswith("C"):
            raise InputError("Текст содержит управляющий/неподдерживаемый Unicode-символ")
        else:
            chars.append(char)
    return " ".join("".join(chars).split())


def alignment(reference: list[str], hypothesis: list[str]) -> dict:
    """Unit-cost Levenshtein; count optimal paths up to two, retain one trace."""
    n, m = len(reference), len(hypothesis)
    if (n + 1) * (m + 1) > LIMIT:
        return {"status": "NOT_EVALUABLE", "reason": "ALIGNMENT_RESOURCE_LIMIT",
                "value": None, "S": None, "D": None, "I": None,
                "numerator": None, "denominator": n}
    costs = [[0] * (m + 1) for _ in range(n + 1)]
    ways = [[1] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        costs[i][0] = i
    for j in range(m + 1):
        costs[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [(costs[i-1][j-1] + (reference[i-1] != hypothesis[j-1]), ways[i-1][j-1]),
                       (costs[i-1][j] + 1, ways[i-1][j]),
                       (costs[i][j-1] + 1, ways[i][j-1])]
            best = min(c for c, _ in options)
            costs[i][j] = best
            ways[i][j] = min(2, sum(w for c, w in options if c == best))
    trace = []
    i, j = n, m
    while i or j:
        # This order is also used for ties; indices always address original tokens.
        if i and j and reference[i-1] == hypothesis[j-1] and costs[i][j] == costs[i-1][j-1]:
            op = "M"
        elif i and j and costs[i][j] == costs[i-1][j-1] + 1:
            op = "S"
        elif i and costs[i][j] == costs[i-1][j] + 1:
            op = "D"
        else:
            op = "I"
        trace.append({"op": op, "reference_index": i-1 if op != "I" else None,
                      "hypothesis_index": j-1 if op != "D" else None,
                      "reference": reference[i-1] if op != "I" else None,
                      "hypothesis": hypothesis[j-1] if op != "D" else None})
        i -= op != "I"
        j -= op != "D"
    trace.reverse()
    counts = {op: sum(x["op"] == op for x in trace) for op in "SDI"}
    errors = sum(counts.values())
    if errors != costs[n][m] or n != sum(x["op"] != "I" for x in trace):
        raise RuntimeError("Internal alignment invariant failed")
    return {"status": "EVALUATED" if n else "NOT_EVALUABLE",
            "reason": None if n else "EMPTY_REFERENCE", **counts,
            "numerator": errors, "denominator": n,
            "value": errors / n if n else None, "alignment": trace,
            "optimal_alignment_ambiguous": ways[n][m] > 1,
            "component_limitation": "S/D/I describe the retained optimal alignment; other optimal decompositions may exist"}


def text_metrics(reference: str, hypothesis: str) -> dict:
    """Mathematical comparison only, NOT evidence of acoustic ground truth."""
    if re.search(r"\[[^\]]*\]", reference) or re.search(r"\[[^\]]*\]", hypothesis):
        return unavailable("UNCERTAIN_OR_MARKED_TEXT: bracket spans require review")
    r, h = normalize(reference), normalize(hypothesis)
    wer = alignment(r.split(), h.split())
    cer = alignment(list(r.replace(" ", "")), list(h.replace(" ", "")))
    return {"status": "EVALUATED" if wer["status"] == cer["status"] == "EVALUATED" else "NOT_EVALUABLE",
            "reason": next((x["reason"] for x in (wer, cer) if x["status"] != "EVALUATED"), None),
            "original": {"reference": reference, "hypothesis": hypothesis},
            "normalized": {"reference": r, "hypothesis": h},
            "normalization": NORMALIZATION,
            "WER": wer, "CER": cer}


def unavailable(reason: str, status: str = "NOT_EVALUABLE") -> dict:
    return {"status": status, "reason": reason, "value": None,
            "numerator": None, "denominator": None}


def finite_number(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def interval(start, end) -> bool:
    return finite_number(start) and finite_number(end) and 0 <= start < end


def segments(document: dict) -> list[dict]:
    rows = document.get("segments")
    if not isinstance(rows, list):
        raise InputError("Автоматический JSON должен содержать список segments (raw ASR или Dialogue)")
    for n, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise InputError(f"segments[{n}]: требуется объект с текстом")
        if not interval(row.get("start"), row.get("end")):
            raise InputError(f"segments[{n}]: непригодный интервал")
    return rows


def review_rows(document: dict, field: str, path: str, conflicts: list) -> list[tuple[str, dict]]:
    """Read optional arrays of objects without letting malformed input reach scoring."""
    rows = document.get(field, [])
    if not isinstance(rows, list):
        conflicts.append({"path": path, "reason": "EXPECTED_LIST"})
        return []
    valid = []
    for i, row in enumerate(rows):
        item_path = f"{path}/{i}"
        if isinstance(row, dict):
            valid.append((item_path, row))
        else:
            conflicts.append({"path": item_path, "reason": "EXPECTED_OBJECT"})
    return valid


def label(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def reference_audit(reference: dict) -> dict:
    """Check active annotation structure and flag unverified data."""
    conflicts, review, assertions, damaged = [], [], [], []
    speakers = reference.get("human_speakers")
    if "human_speakers" in reference and (not isinstance(speakers, dict)
                                           or any(not label(s) or s == "UNKNOWN" for s in speakers)):
        conflicts.append({"path": "/human_speakers", "reason": "INVALID_HUMAN_SPEAKERS"})
    mapping = reference.get("global_mapping_to_model_speakers")
    if mapping is not None and (not isinstance(mapping, dict) or any(
            not label(k) or not label(v) or "UNKNOWN" in (k, v)
            or (isinstance(speakers, dict) and k not in speakers)
            for k, v in mapping.items()) or len(set(mapping.values())) != len(mapping)):
        conflicts.append({"path": "/global_mapping_to_model_speakers", "reason": "INVALID_SPEAKER_MAP"})

    def inspect_unit(path, unit, *, speaker_required=False, scoped=False):
        assertions.append({**unit, "path": path})
        text, speaker = unit.get("text"), unit.get("speaker")
        if not isinstance(text, str):
            conflicts.append({"path": path + "/text", "reason": "MISSING_OR_INVALID_HUMAN_TEXT"})
        elif "??" in text or "[" in text:
            review.append({"path": path + "/text", "reason": "UNCERTAIN_HUMAN_TEXT"})
        if ((speaker_required and "speaker" not in unit) or
                (speaker is not None and (not label(speaker) or speaker == "UNKNOWN" or
                 (isinstance(speakers, dict) and speaker not in speakers)))):
            conflicts.append({"path": path + "/speaker", "reason": "INVALID_HUMAN_SPEAKER"})
        elif speaker is None and speaker_required:
            review.append({"path": path + "/speaker", "reason": "UNRESOLVED_HUMAN_SPEAKER"})
        start, end = unit.get("exact_start"), unit.get("exact_end")
        if (start is not None or end is not None) and not interval(start, end):
            conflicts.append({"path": path, "reason": "INVALID_OR_PARTIAL_HUMAN_INTERVAL"})
        elif unit.get("boundaries_verified") is not True or not interval(start, end):
            review.append({"path": path, "reason": "UNVERIFIED_HUMAN_BOUNDARIES"})
        for span_path, span in review_rows(unit, "uncertain_spans", path + "/uncertain_spans", conflicts):
            variant = span.get("confirmed_variant")
            if "confirmed_variant" not in span or (variant is not None and not label(variant)):
                conflicts.append({"path": span_path, "reason": "INVALID_UNCERTAIN_SPAN"})
            review.append({"path": span_path, "reason": "UNCERTAIN_HUMAN_SPAN"})
        if scoped:
            if not label(unit.get("id")):
                conflicts.append({"path": path + "/id", "reason": "MISSING_OR_INVALID_UNIT_ID"})
            for field in ("text_verified", "text_complete", "boundaries_verified"):
                if type(unit.get(field)) is not bool:
                    conflicts.append({"path": path + "/" + field, "reason": "EXPECTED_BOOLEAN"})
            if unit.get("text_verified") is not True or unit.get("text_complete") is not True:
                review.append({"path": path, "reason": "UNVERIFIED_OR_INCOMPLETE_HUMAN_TEXT"})

    for path, window in review_rows(reference, "windows", "/windows", conflicts):
        bounds = window.get("approximate_window_seconds")
        if "approximate_window_seconds" in window and (
                not isinstance(bounds, list) or len(bounds) != 2 or not interval(*bounds)):
            conflicts.append({"path": path + "/approximate_window_seconds", "reason": "INVALID_WINDOW"})
        if not any(field in window for field in ("utterances", "sequence")):
            conflicts.append({"path": path, "reason": "MISSING_WINDOW_ANNOTATIONS"})
        for field in ("utterances", "sequence"):
            for unit_path, unit in review_rows(window, field, path + "/" + field, conflicts):
                inspect_unit(unit_path, unit, speaker_required=True)
        sequence = window.get("sequence")
        for field in ("utterance_groups", "near_simultaneous_groups"):
            for group_path, group in review_rows(window, field, path + "/" + field, conflicts):
                ids = group.get("sequence_indices")
                if (not isinstance(sequence, list) or not isinstance(ids, list) or not ids
                        or any(type(i) is not int or not 0 <= i < len(sequence) for i in ids)
                        or len(ids) != len(set(ids)) or any(not isinstance(sequence[i], dict) for i in ids)):
                    conflicts.append({"path": group_path, "reason": "INVALID_SEQUENCE_INDICES"})
                elif field == "utterance_groups":
                    inspect_unit(group_path, group, speaker_required=True)
                    if any(sequence[i].get("speaker") != group.get("speaker") for i in ids):
                        conflicts.append({"path": group_path + "/speaker", "reason": "GROUP_SPEAKER_CONFLICT"})
                    texts = [sequence[i].get("text") for i in ids]
                    if isinstance(group.get("text"), str) and all(isinstance(t, str) for t in texts):
                        if normalize(group["text"]) != normalize(" ".join(texts)):
                            conflicts.append({"path": group_path + "/text", "reason": "GROUP_TEXT_CONFLICT"})
                else:
                    start, end = group.get("exact_overlap_start"), group.get("exact_overlap_end")
                    if start is None and end is None:
                        review.append({"path": group_path, "reason": "UNVERIFIED_HUMAN_OVERLAP"})
                    elif not interval(start, end):
                        conflicts.append({"path": group_path, "reason": "INVALID_OR_PARTIAL_HUMAN_OVERLAP"})
    for field in ("human_turns", "evaluation_units", "short_reply_events"):
        for path, unit in review_rows(reference, field, "/" + field, conflicts):
            inspect_unit(path, unit, speaker_required=field == "human_turns",
                         scoped=field == "evaluation_units")
            if field == "human_turns" and isinstance(unit.get("text"), str) and "??" in unit["text"]:
                damaged.append(int(path.rsplit("/", 1)[1]))
            if field == "short_reply_events" and not isinstance(unit.get("review", {}), dict):
                conflicts.append({"path": path + "/review", "reason": "EXPECTED_OBJECT"})
    recognized = any(k in reference for k in ("windows", "human_turns", "evaluation_units", "short_reply_events"))
    return {"status": "CONFLICT" if conflicts else ("NEEDS_REVIEW" if review or not assertions else "CHECKED"),
            "conflicts": conflicts, "assertions": assertions, "review_needed": review,
            "damaged_human_turn_indices": damaged, "schema_recognized": recognized,
            "limitations": ["Structural consistency is not acoustic verification",
                            "Historical annotation_history is not the active reference"]}


def reference_revision(reference: dict):
    return reference.get("revision_id") or reference.get("last_revision_date") or reference.get("revision")


def audit_review_files(reference: dict, index: dict, sidecar: dict | None) -> list[dict]:
    """Compare separately supplied copies and per-window human assertions."""
    embedded = index.get("human_reference")
    if not isinstance(embedded, dict):
        return [{"path": "/human_reference", "reason": "MISSING_OR_INVALID_EMBEDDED_REFERENCE"}]
    if reference_revision(embedded) != reference_revision(reference):
        return [{"path": "/human_reference", "reason": "REFERENCE_REVISION_MISMATCH",
                 "expected": reference_revision(reference), "actual": reference_revision(embedded)}]
    if embedded != reference:
        return [{"path": "/human_reference", "reason": "EMBEDDED_REFERENCE_CONFLICT"}]

    conflicts = []
    items = review_rows(index, "items", "/items", conflicts)
    windows = reference.get("windows", [])
    for path, item in items:
        if item.get("recording") != reference.get("recording"):
            continue
        for annotation_path, annotation in review_rows(
                item, "confirmed_human_annotations", path + "/confirmed_human_annotations", conflicts):
            # Some cards contain standalone excerpts without a reference-window identifier.
            if "approximate_window_seconds" not in annotation:
                continue
            bounds = annotation["approximate_window_seconds"]
            matches = [w for w in windows if w.get("approximate_window_seconds") == bounds]
            if len(matches) != 1 or matches[0] != annotation:
                conflicts.append({"path": annotation_path, "reason": "WINDOW_ASSERTION_CONFLICT",
                                  "approximate_window_seconds": bounds})
    if sidecar is not None:
        matches = [item for _, item in items if sidecar.get("id") is not None and item.get("id") == sidecar["id"]]
        if len(matches) != 1:
            conflicts.append({"path": "/id", "reason": "REVIEW_ITEM_MISSING_OR_AMBIGUOUS"})
        elif sidecar.get("annotation_revision") != matches[0].get("annotation_revision"):
            conflicts.append({"path": "/annotation_revision", "reason": "REVIEW_ITEM_REVISION_MISMATCH",
                              "expected": matches[0].get("annotation_revision"),
                              "actual": sidecar.get("annotation_revision")})
        elif sidecar != matches[0]:
            conflicts.append({"path": "/", "reason": "REVIEW_ITEM_CONFLICT"})
    return conflicts


def short_reply(event: dict, rows: list[dict]) -> dict:
    """Confirm only from independently reviewed correspondence, never time guesses."""
    text = event.get("text")
    if (not isinstance(text, str) or event.get("uncertain_spans")
            or "[" in text or "??" in text
            or not 1 <= len(normalize(text).split()) <= 3):
        return unavailable("NOT_A_VERIFIED_SHORT_TEXT", "NEEDS_REVIEW")
    target = normalize(text).split()
    candidates = []
    for i, row in enumerate(rows):
        tokens = normalize(row["text"]).split()
        if any(tokens[j:j+len(target)] == target for j in range(len(tokens)-len(target)+1)):
            candidates.append({"segment_index": i, "start": row["start"], "end": row["end"],
                               "text": row["text"], "model_speaker": row.get("speaker"),
                               "timing_is_model_output": True})
    result = {"event": event, "candidates": candidates,
              "speaker_assignment": unavailable("NO_VERIFIED_PEOPLE_TO_CLUSTER_MAP"),
              "status": "INSUFFICIENT_DATA", "reason": "Exact human interval and reviewed correspondence required"}
    if (event.get("text_verified") is not True or event.get("boundaries_verified") is not True
            or not interval(event.get("exact_start"), event.get("exact_end"))):
        return result
    # A reviewer must confirm correspondence/absence, with the candidate indices and evidence.
    review = event.get("review", {})
    if not review.get("reviewer") or not review.get("evidence"):
        return result
    ids = review.get("matched_segment_indices", [])
    if (not isinstance(ids, list) or any(type(i) is not int for i in ids)
            or len(ids) != len(set(ids))
            or (ids and review.get("absence_verified") is True)):
        result.update(reason="CONFLICTING_OR_INVALID_EVENT_REVIEW")
        return result
    possible = {c["segment_index"] for c in candidates}
    if ids and set(ids) <= possible and review.get("correspondence_verified") is True:
        if all(rows[i]["start"] < event["exact_end"] and rows[i]["end"] > event["exact_start"] for i in ids):
            result.update(status="CONFIRMED_FOUND", reason="Independent review confirms this occurrence")
            return result
    if review.get("absence_verified") is True:
        elsewhere = [c for c in candidates if c["end"] <= event["exact_start"] or c["start"] >= event["exact_end"]]
        result.update(status="SIMILAR_ELSEWHERE" if elsewhere else "CONFIRMED_MISSING",
                      reason="Absence at the target independently reviewed", target_missing=True)
    return result


def diarization_readiness(reference: dict, hypothesis: dict) -> dict:
    reasons = []
    turns = reference.get("speaker_turns")
    if reference.get("speaker_timeline_verified") is not True or not isinstance(turns, list):
        reasons.append("NO_COMPLETE_VERIFIED_HUMAN_SPEAKER_TIMELINE")
    elif any(not valid_turn(t) for t in turns):
        reasons.append("INVALID_HUMAN_TURNS")
    uem = reference.get("uem")
    if (reference.get("uem_verified") is not True or not isinstance(uem, list) or not uem
            or any(not isinstance(x, list) or len(x) != 2 or not interval(*x) for x in uem)):
        reasons.append("NO_VERIFIED_UEM")
    elif any(uem[i][0] < uem[i-1][1] for i in range(1, len(uem))):
        reasons.append("UEM_OVERLAPS_OR_IS_UNSORTED")
    regular = hypothesis.get("diarization")
    if not isinstance(regular, list):
        reasons.append("NO_REGULAR_DIARIZATION")
    elif any(not valid_turn(t) for t in regular):
        reasons.append("INVALID_REGULAR_DIARIZATION")
    duration = reference.get("recording_duration")
    hyp_duration = hypothesis.get("duration")
    if duration is not None and (not finite_number(duration) or duration <= 0):
        reasons.append("INVALID_RECORDING_DURATION")
    elif duration is not None and "NO_VERIFIED_UEM" not in reasons and any(end > duration for _, end in uem):
        reasons.append("UEM_OUTSIDE_RECORDING")
    if hyp_duration is not None and (not finite_number(hyp_duration) or hyp_duration <= 0):
        reasons.append("INVALID_HYPOTHESIS_DURATION")
    elif hyp_duration is not None and "NO_VERIFIED_UEM" not in reasons and any(end > hyp_duration for _, end in uem):
        reasons.append("UEM_OUTSIDE_HYPOTHESIS_RECORDING")
    if (not reference.get("recording_sha256")
            or reference.get("recording_sha256") != hypothesis.get("recording_sha256")):
        reasons.append("SHARED_RECORDING_IDENTITY_NOT_VERIFIED")
    mapping = reference.get("global_mapping_to_model_speakers")
    return {"status": "NOT_EVALUABLE" if reasons else "READY_FOR_FUTURE_SCORER",
            "reasons": reasons, "DER": unavailable("USE_BUILD_REPORT_FOR_DER"),
            "assignment_mapping": mapping,
            "assignment_status": "NEEDS_REVIEW" if not mapping else "MAP_PRESENT_REQUIRES_VALIDATION",
            "UNKNOWN_policy": "abstention, never an extra human speaker",
            "limitation": "Word attribution and DER use separate protocols"}


def historical_recording(manifest_path, recording_file, hypothesis, hypothesis_file):
    """Verify legacy Dialogue with the baseline manifest and its completed export report."""
    manifest = load(manifest_path)
    if manifest.get("completed") is not True:
        raise InputError("DER baseline manifest is incomplete")
    recording_name = Path(recording_file["path"]).name
    expected_hash = recording_file["sha256"]
    before = manifest.get("critical_hashes_before", {})
    after = manifest.get("critical_hashes_after", {})
    source_keys = [key for key, value in before.items()
                   if key.replace("\\", "/") == f"inputs/{recording_name}" and value == expected_hash
                   and after.get(key) == value]
    matches = []
    for case in manifest.get("cases", {}).values():
        latest = case.get("latest_report")
        if case.get("completed") is not True or not latest or latest not in case.get("attempts", []):
            continue
        path = Path(latest)
        if not path.is_absolute():
            path = manifest_path.parent / path
        report = load(path)
        export = report.get("checks", {}).get("exports", {}).get("json", {})
        if (report.get("completed") is True and report.get("source") == recording_name
                and export.get("sha256") == hypothesis_file["sha256"]):
            matches.append(fingerprint(path))
    if len(source_keys) != 1 or len(matches) != 1 or hypothesis.get("source") != recording_name:
        raise InputError("DER manifest cannot bind this export to the recording")
    return {"manifest": fingerprint(manifest_path), "baseline_report": matches[0]}


def evaluate_diarization(reference, hypothesis, audit, sources, *, collar, include_overlap):
    checks = diarization_readiness(reference, hypothesis)
    reasons = checks["reasons"]
    if audit["conflicts"]:
        reasons.append("REFERENCE_CONFLICT")
    recording_hash = reference.get("recording_sha256")
    if not isinstance(recording_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", recording_hash):
        reasons.append("INVALID_OR_MISSING_RECORDING_SHA256")
    if reference_revision(reference) is None:
        reasons.append("MISSING_REFERENCE_REVISION")
    if sources.get("recording") and sources["recording"]["sha256"] != recording_hash:
        reasons.append("RECORDING_FILE_HASH_MISMATCH")
    if reasons:
        result = {**unavailable(reasons[0]), "MISS": None, "FA": None, "CONF": None, "TOTAL": None,
                  "mapping": None, "speaker_counts_in_uem": None, "uem": reference.get("uem"),
                  "protocol": {"collar_seconds": collar, "include_overlap": include_overlap,
                               "hypothesis": "regular", "mapping": "global_one_to_one_per_recording"}}
    else:
        result = der(reference["speaker_turns"], hypothesis["diarization"], reference["uem"],
                     collar=collar, include_overlap=include_overlap)
    result.update(sources=sources, reference_revision=reference_revision(reference),
                  recording_sha256=recording_hash, scorer_version=VERSION,
                  limitations=["The optimum mapping is local to this recording and protocol",
                               "Diarization scoring does not measure word speaker attribution"])
    return {**checks, "status": result["status"], "DER": result}


def evaluate_scope(reference: dict, hypothesis: dict, scope: dict | None, hashes: dict) -> dict:
    if scope is None:
        return unavailable("NO_VERIFIED_SCOPE: partial/legacy references cannot be scored as full recordings")
    for key in ("reference_sha256", "hypothesis_sha256"):
        if scope.get(key) != hashes[key]:
            return unavailable(f"SCOPE_HASH_MISMATCH: {key}")
    if not scope.get("reviewer") or not scope.get("evidence"):
        return unavailable("SCOPE_REVIEW_PROVENANCE_MISSING")
    if reference.get("recording_sha256") != scope.get("recording_sha256") or not scope.get("recording_sha256"):
        return unavailable("RECORDING_IDENTITY_NOT_VERIFIED")
    units = reference.get("evaluation_units", [])
    matches = [u for u in units if u.get("id") == scope.get("unit_id")]
    if len(matches) != 1:
        return unavailable("VERIFIED_UNIT_NOT_FOUND_OR_DUPLICATE")
    unit = matches[0]
    if unit.get("text_verified") is not True or unit.get("text_complete") is not True:
        return unavailable("INCOMPLETE_OR_UNVERIFIED_REFERENCE")
    if unit.get("uncertain_spans") or "[" in unit.get("text", "") or "??" in unit.get("text", ""):
        return unavailable("UNCERTAIN_SPAN: exclude whole unit, not individual unknown tokens")
    if (unit.get("boundaries_verified") is not True
            or not interval(unit.get("exact_start"), unit.get("exact_end"))):
        return unavailable("NO_EXACT_HUMAN_BOUNDARIES", "NEEDS_REVIEW")
    duration = reference.get("recording_duration")
    if duration is not None and (not finite_number(duration) or duration < unit["exact_end"]):
        return unavailable("INVALID_RECORDING_DURATION_OR_BOUNDARIES")
    if scope.get("correspondence_verified") is not True or scope.get("hypothesis_complete_for_unit") is not True:
        return unavailable("HYPOTHESIS_CORRESPONDENCE_NOT_VERIFIED", "NEEDS_REVIEW")
    rows = segments(hypothesis)
    ids = scope.get("hypothesis_segment_indices")
    if (not isinstance(ids, list) or any(type(i) is not int or i < 0 or i >= len(rows) for i in ids)
            or ids != sorted(set(ids))):
        raise InputError("hypothesis_segment_indices: нужны уникальные возрастающие индексы segments")
    # Empty selection is valid only after an explicit review of absence.
    if not ids and scope.get("absence_verified") is not True:
        return unavailable("EMPTY_SELECTION_WITHOUT_VERIFIED_ABSENCE", "NEEDS_REVIEW")
    if ids and scope.get("absence_verified") is True:
        return unavailable("CONFLICTING_SCOPE_ABSENCE_AND_SELECTION", "NEEDS_REVIEW")
    result = text_metrics(unit["text"], " ".join(rows[i]["text"] for i in ids))
    span = unit["exact_end"] - unit["exact_start"]
    known_duration = duration is not None
    evaluated = result["status"] == "EVALUATED"
    result.update(scope=scope, reference_unit=unit,
                  selected_hypothesis=[{"segment_index": i, **rows[i]} for i in ids],
                  coverage={"scope_seconds": span, "evaluated_seconds": span if evaluated else 0,
                            "recording_seconds": duration if known_duration else None,
                            "fraction": (span / duration if evaluated else 0) if known_duration else None,
                            "not_evaluated_seconds": duration-(span if evaluated else 0) if known_duration else None,
                            "limitation": "Only this verified unit; unknown duration means unknown coverage fraction"})
    return result


def fingerprint(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load(path: Path) -> dict:
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise InputError(f"Повторный JSON-ключ: {key}")
            result[key] = value
        return result
    def nonfinite(value):
        raise InputError(f"Неконечное JSON-число: {value}")
    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            nonfinite(value)
        return parsed
    obj = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_pairs,
                     parse_constant=nonfinite, parse_float=finite_float)
    if not isinstance(obj, dict):
        raise InputError("Корень JSON должен быть объектом")
    return obj


def build_report(reference_path: Path, hypothesis_path: Path, scope_path: Path | None = None,
                 review_index_path: Path | None = None, review_item_path: Path | None = None, *,
                 collar=0, include_overlap=True, recording_path: Path | None = None,
                 der_manifest_path: Path | None = None) -> dict:
    validate_protocol(collar, include_overlap)
    if review_item_path and not review_index_path:
        raise InputError("--review-item требует --review-index")
    reference, hypothesis = load(reference_path), load(hypothesis_path)
    rows = segments(hypothesis)
    rf, hf = fingerprint(reference_path), fingerprint(hypothesis_path)
    scope = load(scope_path) if scope_path else None
    audit = reference_audit(reference)
    index_file = fingerprint(review_index_path) if review_index_path else None
    item_file = fingerprint(review_item_path) if review_item_path else None
    if review_index_path and not audit["conflicts"]:
        index = load(review_index_path)
        sidecar = load(review_item_path) if review_item_path else None
        for issue in audit_review_files(reference, index, sidecar):
            item_conflict = issue["reason"].startswith("REVIEW_ITEM_")
            audit["conflicts"].append({**issue, "source_a": index_file if item_conflict else rf,
                                       "source_b": item_file if item_conflict else index_file})
    if audit["conflicts"]:
        audit["status"] = "CONFLICT"
        score = unavailable("REFERENCE_CONFLICT: review conflicting sources")
    else:
        score = evaluate_scope(reference, hypothesis, scope,
                               {"reference_sha256": rf["sha256"], "hypothesis_sha256": hf["sha256"]})
    events = []
    if not audit["conflicts"]:
        for window in reference.get("windows", []):
            for unit in window.get("sequence", []) + window.get("utterances", []):
                if 1 <= len(normalize(unit["text"]).split()) <= 3:
                    events.append({**unit, "text_verified": True,
                                   "approximate_window_seconds": window.get("approximate_window_seconds")})
        events.extend(reference.get("short_reply_events", []))
    der_sources = {"reference": rf, "hypothesis": hf, "review_index": index_file,
                   "review_item": item_file, "algorithm": fingerprint(Path(__file__).with_name("diarization_der.py"))}
    if recording_path:
        der_sources["recording"] = fingerprint(recording_path)
    der_hypothesis = hypothesis
    if der_manifest_path:
        if not recording_path:
            raise InputError("--der-manifest requires --recording")
        der_sources.update(historical_recording(der_manifest_path, der_sources["recording"], hypothesis, hf))
        recorded = der_sources["recording"]["sha256"]
        if "recording_sha256" in hypothesis and hypothesis["recording_sha256"] != recorded:
            raise InputError("DER hypothesis and verified manifest disagree about the recording")
        der_hypothesis = {**hypothesis, "recording_sha256": recorded}
    return {"schema_version": 1, "scorer_version": VERSION,
            "scorer_source": fingerprint(Path(__file__)), "python": sys.version,
            "inputs": {"reference": rf, "hypothesis": hf,
                       "scope": fingerprint(scope_path) if scope_path else None,
                       "review_index": index_file, "review_item": item_file},
            "reference_revision": reference_revision(reference),
            "hypothesis_revision": {"sha256": hf["sha256"], "processed_at": hypothesis.get("processed_at"),
                                    "model_metadata": hypothesis.get("metadata")},
            "normalization": NORMALIZATION, "reference_audit": audit, "text_evaluation": score,
            "coverage": score.get("coverage", {"fraction": None, "evaluated_seconds": 0,
                                                "reason": "No verified evaluable scope"}),
            "short_replies": [short_reply(e, rows) for e in events],
            "diarization": evaluate_diarization(reference, der_hypothesis, audit, der_sources,
                                                collar=collar, include_overlap=include_overlap),
            "limitations": ["No audio listening or ML inference", "No global accuracy percentage",
                            "Input review flags are human assertions, not independently proven by the scorer",
                            "No automatic extraction by approximate/model word boundaries",
                            "No joint-dialogue score implemented"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Независимая оценка сохранённых JSON, без ML")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--hypothesis", type=Path, required=True)
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--recording", type=Path, help="Audio file used to verify recording SHA-256")
    parser.add_argument("--der-manifest", type=Path, help="Baseline manifest binding legacy Dialogue to --recording")
    parser.add_argument("--collar", type=float, default=0, help="DER collar in seconds; only zero is supported")
    parser.add_argument("--exclude-overlap", action="store_true", help="Unsupported DER protocol")
    parser.add_argument("--review-index", type=Path)
    parser.add_argument("--review-item", type=Path, help="Отдельная карточка из review-index для сверки")
    parser.add_argument("--out", type=Path, required=True, help="Новый JSON; существующий файл не перезаписывается")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.reference, args.hypothesis, args.scope, args.review_index, args.review_item,
                              collar=args.collar, include_overlap=not args.exclude_overlap,
                              recording_path=args.recording, der_manifest_path=args.der_manifest)
        code = 0
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
        report = {"status": "INPUT_ERROR", "reason": str(exc), "scorer_version": VERSION}
        code = 2
    try:
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Отчёт не записан: {exc}", file=sys.stderr)
        return 2
    print(f"{report.get('status', report.get('text_evaluation', {}).get('status'))}: {args.out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
