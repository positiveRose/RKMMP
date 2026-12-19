"""Offline experiment using the existing faster-whisper observer and scorer."""
import argparse
import csv
from copy import deepcopy
from datetime import datetime, timezone
from heapq import heappop, heappush
import importlib
import importlib.metadata
import inspect
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unicodedata
import warnings
import wave

import quality_evaluation as scorer
from compare_asr_context import COMMON, digest, observed_run, safe

from config import INPUTS, OUTPUTS, ROOT, project_path
BASE = OUTPUTS / "baseline"
PROC = OUTPUTS / "processing"
CONTEXT = OUTPUTS / "context_comparison"
ASR = PROC / "transcription_cuda.json"
SOURCE = INPUTS / "dialogue_60s.wav"
REFERENCE = OUTPUTS / "second_acceptance/human_reference_20261119.json"
INDEX = BASE / "manual_review/review_index.json"
CARD = BASE / "manual_review/02_review.json"
AUTO = OUTPUTS / "dialogue_60s/transcript.json"
FORCED = OUTPUTS / "dialogue_60s/transcript.json"
PREPARED = BASE / "dialogue_auto/prepared.wav"
VAD_BASE = CONTEXT / "dialogue_false_historical_raw.json"
MODEL_REV = "536b0662742c02347bc0e980a01041f333bce120"
MODEL = project_path(os.getenv("RKMMP_WHISPER_MODEL") or "models/faster-whisper-small")
AREA = (25.5, 31.5)
CUTS = {"A": (23, 37.5), "B": (20, 40)}
UNIT = "dialogue_25_50_31_50"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def waveform(path):
    with wave.open(str(path), "rb") as stream:
        params = stream.getparams()
        require((params.nchannels, params.sampwidth, params.framerate, params.comptype)
                == (1, 2, 16000, "NONE"), f"Unexpected PCM format: {path}")
        return stream.readframes(params.nframes)


def cut_pcm(pcm, start, end):
    first, stop = int(start * 16000), int(end * 16000)
    require(first == start * 16000 and stop == end * 16000
            and 0 <= first < stop <= len(pcm) // 2, "Unrepresentable PCM slice")
    return pcm[first * 2:stop * 2]


def shift_rows(rows, offset, duration):
    shifted = deepcopy(rows)
    for row in shifted:
        for part in [row, *(row.get("words") or [])]:
            a, b = part["start"], part["end"]
            require(scorer.interval(a, b) and b <= duration + 0.000001, f"Invalid local timestamp: {part}")
            part.update(start=round(a + offset, 9), end=round(b + offset, 9))
    return shifted


def select(rows, bounds):
    """Return every intersecting full segment, or refuse a partial segment."""
    begin, end = bounds
    selected = []
    for i, row in enumerate(rows):
        a, b = row["start"], row["end"]
        require(scorer.interval(a, b), f"Invalid segment {i}")
        for word in row.get("words") or []:
            left, right = word["start"], word["end"]
            if left < end and right > begin and (not (a < end and b > begin) or left < begin or right > end):
                raise ValueError(f"Word crosses scope or lies in scope outside selected segments: {i}")
        if a < end and b > begin:
            require(a >= begin and b <= end, f"Boundary crosses segment {i}")
            selected.append(i)
    require(bool(selected), "Empty hypothesis requires independent absence evidence")
    return selected


def score(run, name, rows, source):
    hypothesis = run / f"{name}_hypothesis.json"
    write(hypothesis, {"source": str(source), "source_sha256": digest(source),
                       "segments": rows, "time_scale": "original"})
    try:
        ids = select(rows, AREA)
    except ValueError as exc:
        result = scorer.build_report(REFERENCE, hypothesis, review_index_path=INDEX, review_item_path=CARD)
        result["text_evaluation"] = scorer.unavailable(str(exc))
    else:
        scope = run / f"{name}_scope.json"
        write(scope, {"reference_sha256": digest(REFERENCE), "hypothesis_sha256": digest(hypothesis),
                      "recording_sha256": digest(SOURCE), "unit_id": UNIT,
                      "reviewer": "Пользователь — эталон; анализ сохранённых ASR — агент",
                      "evidence": "Три прослушивания пользователя. Все пересекающие интервал полные "
                                  "ASR-сегменты на шкале оригинала, без отсечения слов.",
                      "correspondence_verified": True, "hypothesis_complete_for_unit": True,
                      "hypothesis_segment_indices": ids, "area_seconds": AREA})
        result = scorer.build_report(REFERENCE, hypothesis, scope, INDEX, CARD)
    write(run / f"{name}_score.json", result)
    return result["text_evaluation"]


def independent_distance(reference, hypothesis):
    """Shortest-path search tracking distinct optimal S/D/I decompositions."""
    end = (len(reference), len(hypothesis))
    queue = [(0, 0, 0, (0, 0, 0))]
    best, visited, optimal = {}, set(), set()
    while queue:
        cost, i, j, counts = heappop(queue)
        if optimal and cost > sum(next(iter(optimal))):
            break
        if cost > best.get((i, j), cost) or (i, j, counts) in visited:
            continue
        best[i, j] = cost
        visited.add((i, j, counts))
        if (i, j) == end:
            optimal.add(counts)
            continue
        if i < end[0] and j < end[1]:
            substitution = reference[i] != hypothesis[j]
            heappush(queue, (cost + substitution, i + 1, j + 1,
                             (counts[0] + substitution, counts[1], counts[2])))
        if i < end[0]:
            heappush(queue, (cost + 1, i + 1, j, (counts[0], counts[1] + 1, counts[2])))
        if j < end[1]:
            heappush(queue, (cost + 1, i, j + 1, (counts[0], counts[1], counts[2] + 1)))
    return sorted(optimal)


def check_metrics(result):
    if result["status"] != "EVALUATED":
        return {"status": result["status"], "reason": result["reason"]}
    # Independent normalization for these plain Russian/Latin words and punctuation.
    originals = [result["original"][key] for key in ("reference", "hypothesis")]
    for value in originals:
        require(all(c.isalpha() or c.isspace() or c in ".,!?" for c in value),
                "Independent check requires plain words and known separators")
    strings = [" ".join(re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", s).casefold()))
               for s in originals]
    require(strings == list(result["normalized"].values()), "Normalization disagreement")
    checks = {}
    for key, tokens in (("WER", [s.split() for s in strings]), ("CER", [list(s.replace(" ", "")) for s in strings])):
        ref, hyp = tokens
        metric = result[key]
        optimal = independent_distance(ref, hyp)
        counts = tuple(metric[op] for op in "SDI")
        trace = metric["alignment"]
        require(counts in optimal and sum(counts) == metric["numerator"]
                and len(ref) == metric["denominator"] and metric["value"] == sum(counts) / len(ref)
                and [a["reference"] for a in trace if a["op"] != "I"] == ref
                and [a["hypothesis"] for a in trace if a["op"] != "D"] == hyp
                and all(sum(a["op"] == op for a in trace) == n for op, n in zip("SDI", counts)),
                f"Independent check disagrees: {key}")
        checks[key] = {"reference_count": len(ref), "hypothesis_count": len(hyp), "distance": sum(counts),
                       "optimal_SDI": optimal, "verified_scored_SDI": counts}
    return checks


def confirm_reference(run, case):
    sheet = INDEX.with_name("review_sheet.tsv")
    pathlist = (REFERENCE, INDEX, CARD, sheet)
    previous = run / "previous_human_revision"
    previous.mkdir()
    for path in pathlist:
        (previous / path.name).write_bytes(path.read_bytes())
    ref, index, card = [read(path) for path in pathlist[:3]]
    item = next(x for x in index["items"] if x["id"] == 2)
    require(index["human_reference"] == ref and item == card, "Prior human mirrors differ")
    require(ref["recording_sha256"] == digest(SOURCE), "Reference recording mismatch")
    entry = next(w for w in ref["windows"] if w.get("approximate_window_seconds") == [26, 31])
    require([(x["text"].casefold(), x["speaker"]) for x in entry["sequence"]] ==
            [(row["text"].casefold(), row["speaker"]) for row in case["sequence"]],
            "Prior human sequence differs from the new confirmation")
    revision = case["revision_id"]
    ref["annotation_history"].append({
        "date": case["date"], "timezone": case["timezone"], "revision_id": revision,
        "supersedes_revision": ref["revision_id"], "previous_window": deepcopy(entry),
        "source": case["source"],
        "confirmed": case["confirmed"],
        "agent_listened": False, "individual_word_times": None,
        "exact_human_overlap": None, "global_mapping": None, "individual_ASR_correspondence": None})
    ref.update(revision_id=revision, last_revision_date=case["date"], recording_duration=60.0)
    entry.update(region_completeness_verified=True, boundaries_verified=True, evaluation_unit_id=UNIT)
    entry["note"] = case["note"]
    ref["evaluation_units"] = [{
        "id": UNIT, "text": case["reference_text"],
        "exact_start": AREA[0], "exact_end": AREA[1], "clip_start": 1.50, "clip_end": 7.50,
        "text_verified": True, "text_complete": True, "boundaries_verified": True,
        "no_clipped_words_verified": True, "uncertain_spans": [],
        "confirmation": case["confirmation"], "speaker_timing_verified": False}]
    human_fields = dict(human_start=AREA[0], human_end=AREA[1],
                        text_certainty="complete_verified_within_human_bounds",
                        timing_certainty="region_edges_verified_individual_times_unknown",
                        comment=case["comment"], uncertain_details=case["uncertain_details"],
                        required_clarification="")
    item.update(human_fields, annotation_revision=revision,
                annotation_source=case["annotation_source"],
                confirmed_human_annotations=[entry])
    index["human_reference"] = ref
    require(not scorer.reference_audit(ref)["conflicts"], "Updated human structure conflicts")
    require(not scorer.audit_review_files(ref, index, item), "Updated human mirrors conflict")
    replacements = {}
    for path, value in zip(pathlist[:3], (ref, index, item)):
        staged = previous.parent / (path.name + ".new")
        write(staged, value)
        replacements[path] = staged
    original_sheet = sheet.read_bytes()
    sheet_encoding = "utf-8-sig" if original_sheet.startswith(b"\xef\xbb\xbf") else "utf-8"
    lines = original_sheet.decode(sheet_encoding).splitlines(keepends=True)
    columns = next(csv.reader(lines[:1], delimiter="\t"))
    for i, line in enumerate(lines[1:], 1):
        row = next(csv.reader([line], delimiter="\t"))
        if row and row[0] == "2":
            fields = dict(zip(columns, row, strict=True))
            fields.update(human_fields)
            rendered = io.StringIO()
            csv.writer(rendered, delimiter="\t", quoting=csv.QUOTE_ALL,
                       lineterminator="\r\n" if line.endswith("\r\n") else "\n").writerow(fields.values())
            lines[i] = rendered.getvalue()
            break
    else:
        raise ValueError("No review-sheet row 2")
    staged = run / (sheet.name + ".new")
    staged.write_bytes("".join(lines).encode(sheet_encoding))
    replacements[sheet] = staged
    for path, staged in replacements.items():
        staged.replace(path)
    write(run / "human_revision.json", {"version": revision, "recording_sha256": digest(SOURCE),
                                        "updated_sha256": {str(path): digest(path) for path in pathlist},
                                        "previous_sha256": {str(path): digest(previous / path.name) for path in pathlist}})


def protected():
    return {str(path): digest(path) for path in [
        SOURCE, ASR, ASR.with_suffix(".evidence.json"), PROC / "settings.json",
        PROC / "diarization_cuda.json", AUTO, FORCED, PREPARED, VAD_BASE, CONTEXT / "decoder_stages.json",
        BASE / "manifest.json", BASE / "model_asset_hashes_after.json", INDEX.with_name("02_dialogue_24_33.wav"),
        Path("quality_evaluation.py"), Path("config.py"), Path("app.py"), Path("cli.py"),
        Path("requirements.txt"), Path("requirements-core.txt"), Path("compare_asr_context.py"),
        *sorted(Path("src").glob("*.py")),
    ]}


def prepare(run, case):
    write(run / "protected_before.json", protected())
    pcm = waveform(PREPARED)
    require(pcm == waveform(SOURCE) and len(pcm) == 960000 * 2, "Historical PCM differs from source")
    historical = read(PREPARED.with_name("report.json"))
    require(Path(historical["processing_archive"]).resolve() == PROC.resolve()
            and historical["prepared_audio"]["sha256"] == digest(PREPARED), "Unverified prepared WAV")
    confirm_reference(run, case)
    evidence = read(ASR.with_suffix(".evidence.json"))
    write(run / "frozen_protocol.json", {
        "time_utc": datetime.now(timezone.utc).isoformat(), "area": AREA, "unit": UNIT,
        "recording_sha256": digest(SOURCE), "prepared_sha256": digest(PREPARED),
        "reference_sha256": digest(REFERENCE), "reference_revision": scorer.reference_revision(read(REFERENCE)),
        "reference_text": read(REFERENCE)["evaluation_units"][0]["text"],
        "baseline_raw_path": str(ASR), "baseline_raw_sha256": digest(ASR),
        "normalization": scorer.NORMALIZATION, "baseline_evidence": evidence,
        "cuts": CUTS, "neighbor_comparison": {"common": CUTS["A"], "inner": [23.5, 37.0],
            "edge_policy": "0.5 s inward at both A input edges, fixed before decoding. Inspect edge intersections separately."},
        "selection": "All nonempty temporally intersecting full raw segments; refuse boundary crossings or unresolved absence.",
        "limitations": "Only six seconds of human text. No DER, word-boundary accuracy, or independent generalization.",
    })
    raw = read(ASR)
    baseline = score(run, "baseline", raw["raw_segments"], ASR)
    require(baseline["status"] == "EVALUATED", f"Baseline rejected: {baseline.get('reason')}")
    write(run / "baseline_independent_check.json", check_metrics(baseline))
    trace = {}
    for name, rows in (("raw", raw["raw_segments"]), ("cleaned", raw["segments"]),
                       ("Dialogue_auto", read(AUTO)["segments"]), ("Dialogue_forced2", read(FORCED)["segments"])):
        ids = select(rows, AREA)
        trace[name] = {"indices": ids, "text": " ".join(rows[i]["text"] for i in ids),
                       "normalized": scorer.normalize(" ".join(rows[i]["text"] for i in ids)),
                       "rows": [rows[i] for i in ids]}
    require(len({layer["normalized"] for layer in trace.values()}) == 1, "Text changes between layers")
    write(run / "baseline_text_layers.json", trace)
    cuts = {}
    for name, (start, end) in CUTS.items():
        dest = run / f"{name}.wav"
        samples = cut_pcm(pcm, start, end)
        with dest.open("xb") as raw_file, wave.open(raw_file, "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(samples)
        require(waveform(dest) == samples, "PCM round-trip mismatch")
        cuts[name] = {"input_seconds": [start, end], "first_sample": int(start * 16000),
                      "stop_sample_exclusive": int(end * 16000), "sample_count": len(samples) // 2,
                      "wav_sha256": digest(dest), "pcm_byte_identical_to_source_slice": True}
    write(run / "cuts.json", cuts)


def preflight(run):
    from src.runtime import configure_cuda_dlls
    configure_cuda_dlls()
    import ctranslate2
    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions
    from dataclasses import asdict

    historical = read(BASE / "manifest.json")
    evidence = read(ASR.with_suffix(".evidence.json"))
    versions = {name: importlib.metadata.version(name) for name in historical["versions"]}
    assets = {a["path"]: digest(Path(a["path"])) for a in read(BASE / "model_asset_hashes_after.json")["assets"]
              if a["snapshot"] == MODEL_REV}
    expected = {a["path"]: a["sha256"] for a in read(BASE / "model_asset_hashes_after.json")["assets"]
                if a["snapshot"] == MODEL_REV}
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                   "--format=csv,noheader"], text=True).strip()
    old_raw = read(VAD_BASE)
    windows = read(CONTEXT / "decoder_stages.json")["dialogue_false"]
    files = [str(p).replace("/", "\\") for p in (Path("src/transcription.py"), Path("src/worker.py"))]
    kwargs = {**COMMON, "condition_on_previous_text": False}
    checks = {
        "python": sys.version == historical["python_version"],
        "versions": versions == historical["versions"],
        "gpu_driver": gpu == historical["gpu_query"]["stdout"].strip(),
        "compute_type": "float16" in ctranslate2.get_supported_compute_types("cuda"),
        "model_assets": bool(assets) and assets == expected and Path(next(iter(assets))).parent == MODEL,
        "production_asr_and_worker_sources": all(digest(Path(name)) == historical["critical_hashes_before"][name]
                                                for name in files),
        "explicit_decode_arguments": kwargs == evidence["kwargs"],
        "vad_defaults": safe(asdict(VadOptions())) == evidence["info"]["vad_options"],
        "historical_asr_observation_matches": old_raw["raw_segments"] == read(ASR)["raw_segments"]
        and canonical_info(old_raw["info"]) == canonical_info(evidence["info"]),
        "prepared_pcm_equals_original": waveform(PREPARED) == waveform(SOURCE),
    }
    result = {"checks": checks, "comparable": all(checks.values()), "versions": versions,
              "gpu": gpu, "python": sys.version, "executable": sys.executable, "assets": assets,
              "explicit_kwargs": kwargs, "transcribe_signature": str(inspect.signature(WhisperModel.transcribe)),
              "historical_info": evidence["info"], "baseline_vad": old_raw["vad_observation"],
              "baseline_decode_windows": windows,
              "baseline_observation_provenance": str(CONTEXT)}
    write(run / "preflight.json", result)
    return result


def canonical_info(info):
    """The generator turns the default string '0' into [0.0] after VAD runs."""
    result = deepcopy(info)
    options = result["transcription_options"]
    if options["clip_timestamps"] == "0":
        options["clip_timestamps"] = [0.0]
    return result


def run_asr(run, name, path, origin):
    from src.runtime import configure_cuda_dlls
    configure_cuda_dlls()
    import soundfile as sf
    from faster_whisper import WhisperModel

    module = importlib.import_module("faster_whisper.transcribe")
    samples, rate = sf.read(path, dtype="float32")
    require(rate == 16000 and samples.ndim == 1 and len(samples) * 2 == len(waveform(path)),
            "Model input is not the verified PCM")
    duration = len(samples) / rate
    started = datetime.now(timezone.utc).isoformat()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        init = time.perf_counter()
        model = WhisperModel(str(MODEL), device="cuda", compute_type="float16",
                             num_workers=1, local_files_only=True)
        model_seconds = time.perf_counter() - init
        observation = observed_run(model, module, samples, False)
    observation.update(started_utc=started, input=str(path), input_sha256=digest(path),
                       input_samples=len(samples), rate=rate, original_offset=origin,
                       model_revision=MODEL_REV, actual_device=model.model.device,
                       actual_compute_type=model.model.compute_type, model_load_seconds=model_seconds,
                       kwargs={**COMMON, "condition_on_previous_text": False},
                       cuda_workers=1, raw_time_scale="crop PCM, VAD decompression already applied by Whisper",
                       decode_window_scale="VAD compact time; input_original_spans in observer are crop-relative",
                       warnings=[str(w.message) for w in caught], errors=[])
    raw_path = run / f"{name}_raw.json"
    write(raw_path, observation)
    # The persisted JSON represents numpy scalar times as ordinary JSON numbers.
    # Analyze that exact artifact so replay makes the same decision as a live run.
    evaluate_saved(run, name)
    return observation


def evaluate_saved(run, name):
    raw_path = run / f"{name}_raw.json"
    observation = read(raw_path)
    rate = observation["rate"]
    duration = observation["input_samples"] / rate
    require(rate == 16000 and digest(Path(observation["input"])) == observation["input_sha256"],
            "Persisted input WAV mismatch")
    historical = read(ASR.with_suffix(".evidence.json"))
    expected_options = ("transcription_options", "vad_options")
    check = {"same_effective_options": all(canonical_info(safe(observation["info"]))[k]
                                           == canonical_info(historical["info"])[k]
                                           for k in expected_options),
             "same_device_and_compute_type": (observation["actual_device"], observation["actual_compute_type"])
             == (historical["actual_device"], historical["actual_compute_type"]),
             "language_and_duration": observation["info"]["language"] == historical["info"]["language"]
             and observation["info"]["duration"] == duration}
    chunks = observation["vad_observation"]["speech_chunks_samples"]
    check["vad_sample_geometry"] = (all(0 <= c["start"] < c["end"] <= observation["input_samples"] for c in chunks)
                                    and all(a["end"] <= b["start"] for a, b in zip(chunks, chunks[1:]))
                                    and sum(c["end"] - c["start"] for c in chunks) / rate
                                    == observation["info"]["duration_after_vad"])
    try:
        original_rows = shift_rows(observation["raw_segments"], observation["original_offset"], duration)
    except ValueError as exc:
        check.update(timestamps_valid=False, failure=str(exc))
        write(run / f"{name}_conditions.json", check)
        write(run / f"{name}_not_evaluable.json", scorer.unavailable(str(exc)))
        return
    check["timestamps_valid"] = True
    write(run / f"{name}_conditions.json", check)
    require(all(check.values()), f"{name} effective settings or VAD are not comparable: {check}")
    result = score(run, name, original_rows, raw_path)
    write(run / f"{name}_independent_check.json", check_metrics(result))


def covered(a, b, turns):
    """Partition by endpoints and count disjoint cells per active speaker."""
    clips = [{"start": max(a, t["start"]), "end": min(b, t["end"]), "speaker": t["speaker"]}
             for t in turns if t["start"] < b and t["end"] > a]
    edges = sorted({x for t in clips for x in (t["start"], t["end"])})
    totals = {}
    for left, right in zip(edges, edges[1:]):
        active = {t["speaker"] for t in clips if t["start"] <= left and right <= t["end"]}
        for speaker in active:
            totals[speaker] = totals.get(speaker, 0) + right - left
    return {"intersections": clips, "seconds": totals, "fraction": {s: v / (b - a) for s, v in totals.items()}}


def diagnose_alignment(run, case):
    asr = read(ASR)
    start, end = case["alignment_window"]
    text = scorer.normalize(case["alignment_text"])

    def target(rows):
        match, = [s for s in rows if start <= s["start"] < end and scorer.normalize(s["text"]) == text]
        return match
    raw, cleaned = target(asr["raw_segments"]), target(asr["segments"])
    diar = read(PROC / "diarization_cuda.json")
    threshold = read(PROC / "settings.json")["min_speaker_coverage"]
    results = []
    for source, word in zip(raw["words"], cleaned["words"], strict=True):
        a, b = word["start"], word["end"]
        require((source["start"], source["end"], source["word"]) == (a, b, word["text"]),
                "Alignment input differs from raw word")
        geometry = {kind: covered(a, b, diar[kind]) for kind in ("regular", "exclusive")}
        mode = "exclusive" if diar["exclusive"] else "regular"
        amounts = sorted(geometry[mode]["seconds"].items(), key=lambda pair: -pair[1])
        expected = (amounts[0][0] if amounts and amounts[0][1] >= threshold * (b - a)
                    and (len(amounts) == 1 or amounts[0][1] - amounts[1][1] >= 1e-6) else None)
        actual = {}
        for name, path in (("auto", AUTO), ("forced2", FORCED)):
            output = read(path)
            actual[name] = next(w["speaker"] for line in output["segments"] for w in line.get("words", [])
                                if (w["start"], w["end"], w["text"]) == (a, b, word["text"]))
        results.append({"word": source, "duration": b - a, "geometry": geometry, "assignment_basis": mode,
                        "expected": expected, "recorded": actual, "match": all(v == expected for v in actual.values())})
    write(run / "alignment_diagnosis.json", {"minimum_fraction": threshold, "tie_seconds": 1e-6,
          "words": results, "matches_saved": all(row["match"] for row in results),
          "human_evidence": "Both words belong to H1. No human word limits or independent cluster mapping."})


def neighborhood(rows, bounds):
    """Keep crossing words visible, with no metrics against unverified speech."""
    left, right = bounds
    result = {"segments": [], "intersecting_words": [], "missing_or_different_word_text": []}
    for i, row in enumerate(rows):
        if row["start"] >= right or row["end"] <= left:
            continue
        words = row.get("words") or []
        result["segments"].append({"index": i, "start": row["start"], "end": row["end"], "text": row["text"],
                                   "crosses_bounds": row["start"] < left or row["end"] > right})
        if scorer.normalize(row["text"]) != scorer.normalize("".join(w["word"] for w in words)):
            result["missing_or_different_word_text"].append(i)
        for w in words:
            if w["start"] < right and w["end"] > left:
                result["intersecting_words"].append({**w, "segment_index": i,
                    "crosses_bounds": w["start"] < left or w["end"] > right})
    return result


def compare_runs(run):
    protocol = read(run / "frozen_protocol.json")
    pre = read(run / "preflight.json")
    comparison = {}
    for name in ("baseline", "A", "B"):
        rows = read(run / f"{name}_hypothesis.json")["segments"]
        score_result = read(run / f"{name}_score.json")["text_evaluation"]
        if name == "baseline":
            spans = pre["baseline_vad"]["speech_chunks_seconds"]
            windows = pre["baseline_decode_windows"]
            vad_duration = pre["historical_info"]["duration_after_vad"]
        else:
            result = read(run / f"{name}_raw.json")
            offset = result["original_offset"]
            source_cut = CUTS[name]
            manifest_cut = read(run / "cuts.json")[name]
            require(offset == source_cut[0] and result["input_samples"] == manifest_cut["sample_count"]
                    and result["input_sha256"] == manifest_cut["wav_sha256"], f"Unverified time offset: {name}")
            spans = [{edge: c[edge] / result["rate"] + offset for edge in ("start", "end")}
                     for c in result["vad_observation"]["speech_chunks_samples"]]
            windows = [{**w, "input_recording_spans": [
                {edge: fragment[edge] + offset for edge in ("start", "end")}
                for fragment in w["input_original_spans"]]} for w in result["decode_windows"]]
            vad_duration = result["info"]["duration_after_vad"]
        inner = protocol["neighbor_comparison"]["inner"]
        comparison[name] = {
            "score": score_result, "target_geometry": neighborhood(rows, AREA),
            "neighbor_common": neighborhood(rows, CUTS["A"]),
            "neighbor_inner_left": neighborhood(rows, (inner[0], AREA[0])),
            "neighbor_inner_right": neighborhood(rows, (AREA[1], inner[1])),
            "edge_left": neighborhood(rows, (CUTS["A"][0], inner[0])),
            "edge_right": neighborhood(rows, (inner[1], CUTS["A"][1])),
            "vad_spans_original": spans, "vad_duration": vad_duration, "decode_windows": windows,
        }
    write(run / "comparison.json", comparison)
    positive = []
    baseline = comparison["baseline"]["score"]
    for name in CUTS:
        result = comparison[name]["score"]
        if result["status"] == "EVALUATED" and result["WER"]["numerator"] == 0 and (
                result["CER"]["value"] <= baseline["CER"]["value"]):
            positive.append(name)
    write(run / "repeat_decision.json", {"eligible": positive,
          "repeat": False if not positive else None, "basis": "Restore both occurrences without any new target errors"})


def finalize(run):
    after = protected()
    write(run / "protected_after.json", after)
    require(after == read(run / "protected_before.json"), "Protected input changed")
    expected_human = read(run / "human_revision.json")["updated_sha256"]
    require(all(digest(Path(p)) == h for p, h in expected_human.items()), "Human revision changed after scoring")
    assets = read(run / "preflight.json")["assets"]
    require(all(digest(Path(p)) == h for p, h in assets.items()), "Whisper model asset changed")
    evidence = ["frozen_protocol.json", "baseline_scope.json", "baseline_score.json",
                "baseline_independent_check.json", "A.wav", "B.wav", "preflight.json",
                "A_raw.json", "B_raw.json", "A_score.json", "B_score.json",
                "comparison.json", "repeat_decision.json", "alignment_diagnosis.json"]
    write(run / "manifest.json", {
        "time_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "interpreter": sys.executable, "scorer": scorer.VERSION, "model_revision": MODEL_REV,
        "versions": read(run / "preflight.json")["versions"], "weight_and_model_component_hashes": assets,
        "protected_hashes_match": True, "protected_files_count": len(after),
        "results_sha256": {name: digest(run / name) for name in evidence},
        "active_human_sha256": expected_human,
        "diagnostics_sha256": {str(p): digest(p) for p in [
            Path(__file__), ROOT / "tests/test_asr_coverage_diagnostic.py"]},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "preflight", "alignment", "control", "A", "B",
                                          "repeat_A", "repeat_B", "score_A", "score_B", "compare", "finalize"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--case", type=Path, help="Local case JSON required by prepare and alignment")
    args = parser.parse_args()
    phase, run = args.phase, args.run
    if phase in ("prepare", "alignment") and args.case is None:
        parser.error("--case is required for prepare and alignment")
    if phase == "prepare":
        prepare(run, read(args.case))
    elif phase == "alignment":
        diagnose_alignment(run, read(args.case))
    elif phase.startswith("score_"):
        evaluate_saved(run, phase.removeprefix("score_"))
    elif phase == "compare":
        compare_runs(run)
    elif phase == "finalize":
        finalize(run)
    elif phase == "preflight":
        require((run / "baseline_independent_check.json").exists(), "Baseline not established")
        preflight(run)
    else:
        require((run / "baseline_independent_check.json").exists(), "Baseline not established")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        ready = read(run / "preflight.json")
        if phase == "control":
            run_asr(run, phase, PREPARED, 0)
        else:
            control = run / "control_raw.json"
            require(ready["comparable"] or (control.exists()
                    and safe(read(control)["raw_segments"]) == read(ASR)["raw_segments"]),
                    "Comparable full baseline not established")
            cut = phase[-1]
            run_asr(run, phase, run / f"{cut}.wav", CUTS[cut][0])
    print(f"{phase}: {run}")


if __name__ == "__main__":
    main()
