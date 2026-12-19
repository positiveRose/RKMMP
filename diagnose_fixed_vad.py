"""Cross the two archived PCM signals and sample-index VAD maps offline."""
import argparse
from bisect import bisect_left, bisect_right
from dataclasses import asdict
from hashlib import sha256
import importlib
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import diagnose_asr_coverage as base

RATE = 16000
GAIN_RUN = base.OUTPUTS / "uncertainty_amplitude"
HISTORY = {"A": base.CONTEXT / "dialogue_false_raw.json", "D": GAIN_RUN / "G1_raw.json"}
HISTORICAL_SCORES = {
    "A": base.OUTPUTS / "asr_coverage/baseline_score.json",
    "D": GAIN_RUN / "G1_score.json",
}
INPUTS = {"A": base.SOURCE, "D": GAIN_RUN / "G1.wav"}
DESIGN = {"A": ("A", "A"), "B": ("D", "A"), "C": ("A", "D"), "D": ("D", "D"),
          "repeat_C": ("A", "D")}


def sample_map(chunks, count):
    spans = []
    cursor, stop = 0, 0
    for chunk in chunks:
        start, end = chunk["start"], chunk["end"]
        base.require(type(start) == type(end) == int and stop <= start < end <= count,
                     "VAD intervals must be ordered disjoint sample ranges")
        spans.append((start, end, cursor, cursor + end - start))
        cursor, stop = spans[-1][3], end
    base.require(spans, "Empty saved VAD map")
    return spans


def project_window(spans, begin, end):
    return [[start + max(left, begin) - left, start + min(right, end) - left]
            for start, _, left, right in spans if left < end and right > begin]


def check_restoration(compact, raw, spans):
    ends = [s[3] for s in spans]
    base.require(len(compact) == len(raw), "Restoration changed segment count")

    def index(t, end=False):
        search = bisect_left if end else bisect_right
        return min(search(ends, int(t * RATE)), len(ends) - 1)

    def convert(t, i):
        return round(t + (spans[i][0] - spans[i][2]) / RATE, 2)

    for before, after in zip(compact, raw, strict=True):
        expected = []
        for word in before["words"] or []:
            begin, end = word["start"], word["end"]
            i = index((begin + end) / 2)
            expected.append({**word, "start": convert(begin, i), "end": convert(end, i)})
        if expected:
            start, end = expected[0]["start"], expected[-1]["end"]
        else:
            start, end = before["start"], before["end"]
            start, end = convert(start, index(start)), convert(end, index(end, end=True))
        base.require({**before, "start": start, "end": end,
                      "words": expected if expected else before["words"]} == after,
                     "Compact/raw timestamp or payload mismatch")


class FeatureAudit:
    def __init__(self, feature, expected):
        self.feature = feature
        self.expected = expected
        self.hashes = []

    def __getattr__(self, name):
        return getattr(self.feature, name)

    def __call__(self, audio, **kwargs):
        base.require(audio.dtype == np.float32 and np.array_equal(audio, self.expected),
                     "Feature extractor did not receive independently projected PCM")
        self.hashes.append(sha256(audio.tobytes()).hexdigest())
        return self.feature(audio, **kwargs)


def fixed_observation(model, module, audio, chunks):
    spans = sample_map(chunks, len(audio))
    compact = np.concatenate([audio[a:b] for a, b, _, _ in spans])
    feature = FeatureAudit(model.feature_extractor, compact)
    original_restore = module.restore_speech_timestamps
    original_encode = model.encode
    original_collect = module.collect_chunks
    compact_segments, encoded = [], []

    def fixed(signal, options):
        base.require(np.array_equal(signal, audio), "VAD did not receive full original-scale PCM")
        return [dict(chunk) for chunk in chunks]

    def collect(signal, actual, *args, **kwargs):
        base.require(np.array_equal(signal, audio) and actual == chunks, "Unexpected VAD collection arguments")
        return original_collect(signal, actual, *args, **kwargs)

    def restore(segments, actual, rate):
        base.require(actual == chunks and rate == RATE, "Unexpected timestamp restoration map")

        def tap():
            for segment in segments:
                compact_segments.append(asdict(segment))
                yield segment
        return original_restore(tap(), actual, rate)

    def encode(features):
        encoded.append({"shape": features.shape, "sha256": sha256(features.tobytes()).hexdigest()})
        return original_encode(features)

    with (patch.object(module, "get_speech_timestamps", side_effect=fixed) as vad,
          patch.object(module, "collect_chunks", side_effect=collect) as collector,
          patch.object(module, "restore_speech_timestamps", side_effect=restore) as restorer,
          patch.object(model, "feature_extractor", feature),
          patch.object(model, "encode", side_effect=encode)):
        result = base.observed_run(model, module, audio, False)
    base.require((vad.call_count, collector.call_count, len(feature.hashes), restorer.call_count) == (1, 1, 1, 1),
                 "Expected one VAD selection, one collection, one feature input and one restoration")
    check_restoration(compact_segments, result["raw_segments"], spans)
    base.require(len(encoded) == len(result["decode_windows"]), "Unexpected encoder reuse")
    for window, features in zip(result["decode_windows"], encoded, strict=True):
        begin = window["seek_frames"] * (RATE // 100)
        end = begin + window["size_frames"] * (RATE // 100)
        window["input_original_spans_samples"] = project_window(spans, begin, end)
        window["encoder_input"] = features
    result.update(compact_samples=len(compact), compact_pcm_float32_sha256=feature.hashes[0],
                  compact_segments=compact_segments, sample_map=spans,
                  audit={"selection_calls": 1, "collection_calls": 1, "feature_calls": 1,
                         "restoration_calls": 1, "restored_segments_verified": len(compact_segments)})
    return result


def audio_preflight(run):
    a, d = (np.frombuffer(base.waveform(INPUTS[k]), dtype="<i2").astype(np.float64) for k in ("A", "D"))
    expected = 10 ** (-6 / 20)
    error = float(np.max(np.abs(d - a * expected)))
    hashes = {k: base.digest(v) for k, v in INPUTS.items()}
    historical_a = base.read(base.REFERENCE)["recording_sha256"]
    historical_d = base.read(HISTORY["D"])["input_sha256"]
    base.require(hashes == {"A": historical_a, "D": historical_d}, "Archived WAV hashes differ")
    base.require(len(a) == len(d) == 960000 and error <= 0.500000001, "PCM duration or gain mismatch")
    base.require(all(np.max(x) < 32767 and np.min(x) > -32768 for x in (a, d)), "PCM extremum present")
    base.require(base.read(HISTORY["A"])["raw_segments"] == base.read(base.ASR)["raw_segments"]
                 and base.read(HISTORY["A"])["vad_observation"]["speech_chunks_samples"]
                 == base.read(base.VAD_BASE)["vad_observation"]["speech_chunks_samples"],
                 "Baseline observation differs from historical raw")
    base.write(run / "pcm.json", {"sha256": hashes, "rate": RATE, "samples": len(a), "duration": len(a) / RATE,
               "format": "mono PCM16 little endian", "rms_ratio": float(np.linalg.norm(d) / np.linalg.norm(a)),
               "max_quantization_error_pcm_units": error, "peaks": [int(np.max(np.abs(x))) for x in (a, d)],
               "same_sample_positions_verified": True})


def control(result, historical):
    ignored = {"generate_seconds", "encoder_input", "input_original_spans_samples"}
    def windows(record):
        return [{k: v for k, v in w.items() if k not in ignored} for w in record["decode_windows"]]
    return {"raw_including_words": result["raw_segments"] == historical["raw_segments"],
            "info": base.canonical_info(result["info"]) == base.canonical_info(historical["info"]),
            "sample_vad": result["vad_observation"] == historical["vad_observation"],
            "windows_including_tokens": windows(result) == windows(historical)}


def compare_scores(run, name):
    observed = base.read(run / f"{name}_score.json")["text_evaluation"]
    expected = base.read(HISTORICAL_SCORES[name])["text_evaluation"]
    return all(observed[key] == expected[key] for key in ("WER", "CER", "normalized"))


def run_condition(run, name):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from src.runtime import configure_cuda_dlls
    configure_cuda_dlls()
    from faster_whisper import WhisperModel

    preflight = base.read(run / "preflight.json")
    base.require(preflight["comparable"], "Historical environment or controls failed preflight")
    if name in {"B", "C", "repeat_C"}:
        base.require(all(all(base.read(run / f"{k}_control.json").values()) and compare_scores(run, k)
                         for k in ("A", "D")),
                     "A and D must pass before any crossover")
    signal, mapping = DESIGN[name]
    path = INPUTS[signal]
    base.require(base.digest(path) == base.read(run / "pcm.json")["sha256"][signal], "Input WAV drift")
    audio = np.frombuffer(base.waveform(path), dtype="<i2").astype(np.float32) / np.float32(32768)
    historical = base.read(HISTORY[mapping])
    chunks = historical["vad_observation"]["speech_chunks_samples"]
    module = importlib.import_module("faster_whisper.transcribe")
    started = time.perf_counter()
    model = WhisperModel(str(base.MODEL), device="cuda", compute_type="float16", num_workers=1, local_files_only=True)
    load_seconds = time.perf_counter() - started
    base.require((model.model.device, model.model.compute_type) == ("cuda", "float16"), "Backend changed")
    result = fixed_observation(model, module, audio, chunks)
    result = base.safe(result)
    result.update(pcm=str(path), pcm_sha256=base.digest(path), map_source=str(HISTORY[mapping]),
                  map_sha256=base.digest(HISTORY[mapping]), model_revision=base.MODEL_REV,
                  model_load_seconds=load_seconds, kwargs=preflight["explicit_kwargs"],
                  device=model.model.device, compute_type=model.model.compute_type,
                  installed_transcribe_sha256=base.digest(module.__file__))
    base.require(result["vad_observation"]["speech_chunks_samples"] == chunks
                 and result["info"]["duration_after_vad"] == result["compact_samples"] / RATE,
                 "Effective compact duration or VAD differs")
    expected = base.canonical_info(preflight["historical_info"])
    actual = base.canonical_info(result["info"])
    base.require(all(actual[k] == expected[k] for k in ("transcription_options", "vad_options", "language", "duration")),
                 "Effective transcribe configuration changed")
    raw = run / f"{name}_raw.json"
    base.write(raw, result)
    score_saved(run)
    if name in {"A", "D"}:
        checks = {**control(base.read(raw), historical), "text_metrics": compare_scores(run, name)}
        base.write(run / f"{name}_control.json", checks)
        base.require(all(checks.values()), f"Natural control differs: {checks}")


def score_saved(run):
    for name in DESIGN:
        raw = run / f"{name}_raw.json"
        if raw.exists() and not (run / f"{name}_score.json").exists():
            score = base.score(run, name, base.read(raw)["raw_segments"], raw)
            base.write(run / f"{name}_independent_check.json", base.check_metrics(score))


def replay_cleanup(observation):
    """Run the actual project cleanup on saved segments with no model or CUDA work."""
    from config import Settings
    from src.transcription import transcribe

    raw = [SimpleNamespace(**{**r, "words": [SimpleNamespace(**w) for w in r["words"] or []]})
           for r in observation["raw_segments"]]
    model = SimpleNamespace(transcribe=lambda *args, **kwargs: (iter(raw), SimpleNamespace(language="ru")))
    with (patch("faster_whisper.WhisperModel", return_value=model),
          patch("ctranslate2.get_supported_compute_types", return_value={"float16"}),
          patch("src.runtime.configure_cuda_dlls")):
        return transcribe(Path(observation["pcm"]), Settings(), "cuda")


def summarize(run):
    observations = {name: base.read(run / f"{name}_raw.json") for name in DESIGN}
    out = {}
    for name, result in observations.items():
        scope = base.read(run / f"{name}_score.json")["text_evaluation"]
        replay = replay_cleanup(result)
        map_ranges = [(a, b) for a, b, _, _ in result["sample_map"]]
        def find(rows):
            return [r for r in rows if r["end"] > 53 and "кто" in base.scorer.normalize(r["text"]).split()]
        a, b = 919520, 925920  # Historical model 57.47–57.87, not human truth.
        covered = sum(max(0, min(b, end) - max(a, start)) for start, end in map_ranges)
        windows = [w["seek_frames"] for w in result["decode_windows"]
                   if any(start < b and end > a for start, end in w["input_original_spans_samples"])]
        out[name] = {
            "text": scope.get("original", {}).get("hypothesis"), "status": scope["status"],
            "aga_count": scope.get("normalized", {}).get("hypothesis", "").split().count("ага"),
            "metrics": {k: {field: scope[k][field] for field in ("S", "D", "I", "numerator", "denominator", "value")}
                        for k in ("WER", "CER") if k in scope},
            "remaining_target_tokens": [w for w in scope.get("normalized", {}).get("hypothesis", "").split()
                                        if w != "ага"],
            "target_word_times": base.neighborhood(result["raw_segments"], base.AREA),
            "target_seek": sorted({r["seek"] for r in scope.get("selected_hypothesis", [])}),
            "compact_samples": result["compact_samples"], "seconds": result["seconds"],
            "model_load_seconds": result["model_load_seconds"],
            "who": {"historical_model_span_samples": [a, b], "covered_samples": covered,
                    "window_seeks": windows, "raw": find(result["raw_segments"]), "cleaned": find(replay["segments"]),
                    "after_49_raw": base.neighborhood(result["raw_segments"], (49, 60))},
        }
    pairs = {}
    for left, right in ("AB", "CD", "AC", "BD"):
        a, b = (observations[k]["decode_windows"] for k in (left, right))
        pairs[left + right] = [
            {"seek_size": [[w["seek_frames"], w["size_frames"]] for w in (x, y)],
             "same_sample_geometry": x["input_original_spans_samples"] == y["input_original_spans_samples"],
             "same_prompt": x["prompt_tokens"] == y["prompt_tokens"],
             "same_encoder_input": x["encoder_input"] == y["encoder_input"],
             "same_generated_tokens": x["generated_tokens"] == y["generated_tokens"]}
            for x, y in zip(a, b, strict=True)]
    base.write(run / "comparison.json", {"conditions": out, "pairs": pairs,
               "historical_control_scores_match": {k: compare_scores(run, k) for k in "AD"},
               "C_repeat_core_identical": {k: observations["C"][k] == observations["repeat_C"][k]
                   for k in ("info", "raw_segments", "compact_segments", "sample_map", "compact_pcm_float32_sha256")},
               "C_repeat_decode_identical": all({k: v for k, v in a.items() if k != "generate_seconds"}
                   == {k: v for k, v in b.items() if k != "generate_seconds"}
                   for a, b in zip(observations["C"]["decode_windows"],
                                   observations["repeat_C"]["decode_windows"], strict=True)),
               "limits": "Coverage is for a model timestamp. Cleanup replay uses saved ASR, not new ML."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("condition", choices=["prepare", "score", "summarize", *DESIGN])
    args = parser.parse_args()
    if args.condition == "prepare":
        audio_preflight(args.run)
        base.require(base.preflight(args.run)["comparable"], "Control comparability checks failed")
    elif args.condition == "score":
        score_saved(args.run)
    elif args.condition == "summarize":
        summarize(args.run)
    else:
        run_condition(args.run, args.condition)


if __name__ == "__main__":
    main()
