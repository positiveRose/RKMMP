"""Offline diarization replay and controlled full-waveform Whisper diagnostics."""
import argparse
import csv
from dataclasses import asdict
import math
import os
from pathlib import Path
from unittest.mock import patch
import wave

import numpy as np

import diagnose_asr_coverage as base
import quality_evaluation as scorer
from src import alignment
from src.document_export import export_documents
from src.models import Dialogue, TranscriptSegment, Turn, Word

RATE = 16000
THRESHOLD = 0.90
PREVIOUS = base.OUTPUTS / "asr_coverage"
DIAR = base.PROC / "diarization_cuda.json"
WINDOWS = {"target": base.AREA, "aga_search": (25.50, 27.90), "aga_39_46": (39, 46),
           "zlodey_approx": (49, 55), "che_delaem_model": (14.56, 15.06)}


def coverage(start, end, turns):
    """Count disjoint cells with one or multiple distinct active cluster IDs."""
    if not scorer.interval(start, end):
        return {"valid": False, "fractions": {}, "seconds": {}, "simultaneous": 0, "intervals": []}
    geometry = base.covered(start, end, turns)
    pieces = geometry["intersections"]
    edges = sorted({p[k] for p in pieces for k in ("start", "end")})
    intervals = []
    for a, b in zip(edges, edges[1:]):
        speakers = sorted({p["speaker"] for p in pieces if p["start"] <= a and b <= p["end"]})
        if len(speakers) >= 2:
            intervals.append({"start": a, "end": b, "speakers": speakers})
    return {**geometry, "valid": True, "fractions": geometry["fraction"],
            "simultaneous": sum(p["end"] - p["start"] for p in intervals), "intervals": intervals}


def change_assignment(speaker, uncertain, geometry, name):
    if not geometry["valid"]:
        return speaker, uncertain, "invalid_interval"
    if speaker is None:
        return speaker, uncertain, "already_unknown"
    if sum(x + 1e-12 >= THRESHOLD for x in geometry["fractions"].values()) < 2:
        return speaker, uncertain, "insufficient_dual_regular_coverage"
    if name == "D1":
        return speaker, True, "dual_regular_coverage"
    if name == "D2":
        return None, True, "dual_regular_coverage"
    return speaker, uncertain, "baseline"


def rms(signal):
    return float(np.sqrt(np.mean(np.square(np.asarray(signal, dtype=np.float64)))))


def dbfs(value):
    return 20 * math.log10(value) if value > 0 else None


def levels(signal, size, hop):
    starts = np.arange(0, len(signal) - size + 1, hop)
    frames = np.lib.stride_tricks.sliding_window_view(signal, size)[::hop]
    vals = np.sqrt(np.mean(frames * frames, axis=1))
    peak = np.max(np.abs(frames), axis=1)
    db = np.full(len(vals), np.nan)
    nz = vals > 0
    db[nz] = 20 * np.log10(vals[nz])
    return np.column_stack((starts / RATE, (starts + size / 2) / RATE, vals, peak, db,
                            np.r_[np.nan, np.diff(db)], np.r_[np.nan, np.diff(peak)]))


def transformed(pcm, gain):
    scaled = np.rint(np.asarray(pcm, dtype=np.float64) * gain)
    if scaled.min() < -32768 or scaled.max() > 32767:
        raise ValueError("PCM16 would clip")
    return scaled.astype("<i2")


def envelope(count, center, rise_ms):
    """Shared attenuation plateau and return, raised cosine rise around one center."""
    midpoint = round(center * RATE)
    width = round(rise_ms * RATE / 1000)
    falling = midpoint - round(.120 * RATE)
    hold = midpoint - round(.070 * RATE)
    begin, end = midpoint - width // 2, midpoint + width // 2
    factor = np.ones(count)
    factor[falling:hold] = .75 + .25 * np.cos(np.linspace(0, np.pi, hold-falling, endpoint=False))
    factor[hold:begin] = .5
    factor[begin:end] = .75 - .25 * np.cos(np.linspace(0, np.pi, end-begin, endpoint=False))
    return factor


def onset_candidates(main, fast):
    def crossings(rows):
        return [float(r[1]) for r in rows
                if WINDOWS["aga_search"][0] <= r[1] < WINDOWS["aga_search"][1]
                and r[5] >= 6 and r[4] >= -35 and r[4] - r[5] < -35]
    a, b = crossings(main), crossings(fast)
    agreement = [x for x in a if any(abs(x-y) <= .020 for y in b)]
    groups = []
    for pos in agreement:
        if not groups or pos - groups[-1][-1] > .080:
            groups.append([])
        groups[-1].append(pos)
    return {"crossings_20ms": a, "crossings_5ms": b, "agreement_groups": groups,
            "center": groups[0][0] if len(groups) == 1 else None}


def csv_rows(path, columns, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def save_wav(path, pcm):
    with path.open("xb") as output, wave.open(output, "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())
    base.require(base.waveform(path) == pcm.tobytes(), "WAV round trip differs")


def acoustic(run, pcm):
    signal = pcm / 32768.0
    raw = base.read(base.ASR)["raw_segments"]
    diar = base.read(DIAR)
    vad = base.read(base.VAD_BASE)["vad_observation"]["speech_chunks_seconds"]
    main, fast = levels(signal, 320, 160), levels(signal, 80, 40)
    for tag, values in (("20ms", main), ("5ms", fast)):
        csv_rows(run / f"acoustic_{tag}.csv",
                 ("start", "center", "rms", "peak_envelope", "dbfs", "delta_dbfs", "delta_peak"),
                 ([None if np.isnan(x) else float(x) for x in row] for row in values))
    targets = {**WINDOWS}
    for i, word in enumerate(w for s in raw for w in s.get("words") or []
                             if w["word"].strip(" .,!?").casefold() in {"ага", "точно", "два", "да", "нет"}):
        if scorer.interval(word["start"], word["end"]):
            targets[f"recognized_{i}_{word['word'].strip()}"] = (word["start"], word["end"])
    report = {}
    for name, (a, b) in {"full": (0, len(pcm) / RATE), **targets}.items():
        section = signal[round(a*RATE):round(b*RATE)]
        selected = main[(main[:, 1] >= a) & (main[:, 1] < b)]
        high = np.flatnonzero(selected[:, 4] >= -35)
        chunks = np.split(high, np.flatnonzero(np.diff(high) != 1) + 1)
        events = [[float(selected[c[0], 0]), float(selected[c[-1], 0] + .020)]
                  for c in chunks if c.size]
        event_rows = [{"start": max(a, l), "end": min(b, r), "duration": min(b, r) - max(a, l)}
                      for l, r in events if min(b, r) > max(a, l)]
        jumps = selected[np.isfinite(selected[:, 5])]
        sharp = max(jumps, key=lambda r: r[5], default=None)
        report[name] = {"bounds": [a, b], "peak": float(max(abs(section))), "rms": rms(section),
                        "rms_dbfs": dbfs(rms(section)), "at_rails": int(np.count_nonzero(
                            (section == -1) | (section == 32767/32768))),
                        "largest_positive_delta_dbfs": None if sharp is None else [float(sharp[1]), float(sharp[5])],
                        "largest_peak_envelope_change": float(max(abs(selected[np.isfinite(selected[:, 6]), 6]), default=0)),
                        "energy_events": event_rows,
                        "regular_overlap": coverage(a, b, diar["regular"])["intervals"],
                        "regular": [t for t in diar["regular"] if t["start"] < b and t["end"] > a],
                        "exclusive": [t for t in diar["exclusive"] if t["start"] < b and t["end"] > a],
                        "vad": [t for t in vad if t["start"] < b and t["end"] > a],
                        "raw_segments": [t for t in raw if t["start"] < b and t["end"] > a]}
    decision = onset_candidates(main, fast)
    base.write(run / "acoustics.json", {"regions": report, "envelope_decision": decision})
    return decision, main, report["target"]


def prepare(run):
    protected = {**base.protected(), **{str(p): base.digest(p) for p in [
        base.REFERENCE, base.INDEX, base.CARD, base.INDEX.with_name("review_sheet.tsv"),
        PREVIOUS / "baseline_scope.json", PREVIOUS / "baseline_score.json", Path("diagnose_asr_coverage.py")]}}
    base.write(run / "protected_before.json", protected)
    base.write(run / "protocol.json", {
        "threshold_each_regular_cluster": THRESHOLD, "effect": "D1 retain ID mark uncertain; D2 null and uncertain",
        "scope": base.AREA, "normalization": scorer.NORMALIZATION, "baseline": str(PREVIOUS),
        "pcm": "signed PCM16 / 32768", "windows_and_steps_ms": [[20, 10], [5, 2.5]],
        "formulas": "RMS=sqrt(mean(x^2)); dBFS=20*log10(RMS), null for silence; deltas between adjacent finite frames",
        "envelope": "max abs per frame; energy events union of active -35 dBFS windows, not word times",
        "onset_rule": "25.50–27.90 s only. Rise >=6 dB and cross -35 dBFS on both scales within 20 ms. "
                      "Group agreed crossings within 80 ms. Require exactly one group, use its first 20ms center.",
        "E": "0.5→1 raised cosine, durations 5/50 ms centered at selected transition; identical leading fade at "
             "center-120 to center-70 ms and plateau 0.5; unity outside. Mixed PCM, not speaker-specific.",
        "G": "-6 dB and +6 dB, cap positive gain by peak to -1 dBFS in 0.1 dB steps if needed; skip if cap <1 dB",
        "neighbor_bounds": [23, 37.5], "repeat_rule": "Repeat at most one substantial WER/CER change "
                    "or changed target evaluability. Prefer a positive result; otherwise largest measurable degradation.",
    })
    source = base.waveform(base.PREPARED)
    base.require(source == base.waveform(base.SOURCE), "Prepared PCM differs")
    pcm = np.frombuffer(source, dtype="<i2")
    decision, main, target = acoustic(run, pcm)
    make_plot(run, pcm, main, target)
    peak = float(max(np.abs(pcm.astype(float))) / 32768)
    capped = math.floor((dbfs(1 / peak) - 1) * 10) / 10
    gains = {"G1": 10 ** (-6/20)}
    g_db = {"G1": -6}
    if max(pcm) * 10**(.3) <= 32767 and min(pcm) * 10**(.3) >= -32768:
        g_db["G2"] = 6
    elif capped >= 1:
        g_db["G2"] = capped
    if "G2" in g_db:
        gains["G2"] = 10 ** (g_db["G2"]/20)
    if decision["center"] is not None:
        for name, width in (("E1", 5), ("E2", 50)):
            gains[name] = envelope(len(pcm), decision["center"], width)
    variants = {}
    for name, gain in gains.items():
        output = transformed(pcm, gain)
        dest = run / f"{name}.wav"
        save_wav(dest, output)
        a, b = [round(x*RATE) for x in base.AREA]
        variants[name] = {"sha256": base.digest(dest), "samples": len(output),
                          "nominal_db": g_db.get(name), "peak": float(max(np.abs(output.astype(float))) / 32768),
                          "rails": int(np.count_nonzero((output == -32768) | (output == 32767))),
                          "full_rms_delta_db": dbfs(rms(output) / rms(pcm)),
                          "target_rms_delta_db": dbfs(rms(output[a:b]) / rms(pcm[a:b]))}
        if name.startswith("E"):
            mid = round(decision["center"] * RATE)
            local = slice(mid - 1920, mid + 400)
            variants[name].update(center=decision["center"], rise_ms=5 if name == "E1" else 50,
                                  local_rms_delta_db=dbfs(rms(output[local]) / rms(pcm[local])))
    base.write(run / "transforms.json", {"variants": variants, "positive_headroom_cap_db": capped,
                                       "envelope_decision": decision})


def make_plot(run, pcm, main, geometry):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        base.write(run / "plot_status.json", {"status": "matplotlib unavailable; CSV/JSON saved"})
        return
    a, b = base.AREA
    i, j = round(a * RATE), round(b * RATE)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 6), layout="constrained")
    axes[0].plot(np.arange(i, j) / RATE, pcm[i:j] / 32768.0, lw=.45)
    axes[0].set_ylabel("PCM / 32768")
    axes[1].plot(main[:, 1], main[:, 4], lw=1.1)
    axes[1].set_ylabel("RMS, dBFS")
    axes[1].set_ylim(-85, 0)
    tracks = ("vad", "regular", "exclusive", "raw_segments")
    for level, name in enumerate(tracks):
        for row in geometry[name]:
            start, end = max(a, row["start"]), min(b, row["end"])
            color = {"SPEAKER_00": "#20639b", "SPEAKER_01": "#d97706"}.get(row.get("speaker"), "#27865d")
            dy = -.10 if row.get("speaker") == "SPEAKER_01" else .10
            axes[2].broken_barh([(start, end-start)], (level + dy - .08, .16), facecolors=color)
            if name == "raw_segments":
                axes[2].text((start+end)/2, level+.22, row["text"].strip(), ha="center", fontsize=8)
    for axis in axes:
        for span in geometry["regular_overlap"]:
            axis.axvspan(span["start"], span["end"], color="#9b5de5", alpha=.17)
        axis.set_xlim(a, b)
        axis.grid(axis="x", alpha=.2)
    axes[2].set_yticks(range(4), ["VAD", "Regular", "Exclusive", "Raw ASR"])
    axes[2].set_ylim(-.3, 3.6)
    axes[2].set_xlabel("Время оригинала, с · 00 синий, 01 оранжевый, regular overlap фиолетовый")
    fig.savefig(run / "target.png", dpi=145)
    plt.close(fig)


def diarization_replay(run):
    raw = base.read(base.ASR)
    data = base.read(DIAR)
    settings = base.read(base.PROC / "settings.json")
    regular = [Turn(**t) for t in data["regular"]]
    exclusive = [Turn(**t) for t in data["exclusive"]]
    transcript = [TranscriptSegment(**{**s, "words": [Word(**w) for w in s["words"]]})
                  for s in raw["segments"]]
    original = alignment.assign
    labels = ["D0", "D1", "D2"]
    outputs, all_rows = {}, {}
    for name in labels:
        rows = []

        def assign(item, turns, threshold):
            speaker, uncertain = original(item, turns, threshold)
            if not isinstance(item, Word):
                return speaker, uncertain
            r = coverage(item.start, item.end, data["regular"])
            e = coverage(item.start, item.end, data["exclusive"])
            chosen, flag, why = change_assignment(speaker, uncertain, r, name)
            token = scorer.normalize(item.text)
            annotation = None
            if (item.start, token) in {(14.56, "чё"), (14.72, "делаем")}:
                annotation = "Verified same human H1; no independently verified cluster"
            elif base.AREA[0] <= item.start < base.AREA[1]:
                annotation = "Human region confirmed; no independent per-word cluster truth"
            rows.append({**asdict(item), "regular": r, "exclusive": e,
                         "baseline_speaker": speaker, "baseline_uncertain": uncertain,
                         "speaker": chosen, "uncertain": flag, "reason": why,
                         "human_evidence": annotation, "speaker_id_truth": None})
            return chosen, flag

        with patch.object(alignment, "assign", assign):
            result = alignment.align(transcript, regular, exclusive, settings["merge_gap"],
                                     settings["min_speaker_coverage"])
        all_rows[name] = rows
        outputs[name] = result
    saved = base.read(base.AUTO)
    base.require([asdict(s) for s in outputs["D0"]] == saved["segments"]
                 == base.read(base.FORCED)["segments"], "D0 replay differs from baseline")
    def speech_tokens(items):
        return [(w["start"], w["end"], w["text"]) for item in items for w in item.words]
    ref_tokens = speech_tokens(outputs["D0"])
    summary = {}
    for name in labels:
        segments, rows = outputs[name], all_rows[name]
        base.require(speech_tokens(segments) == ref_tokens and
                     scorer.normalize(" ".join(s.text for s in segments)) ==
                     scorer.normalize(" ".join(s.text for s in outputs["D0"])), "Dialogue text or word time modified")
        confidence = [r for r in rows if r["speaker"] is not None and not r["uncertain"]]
        seconds = sum(r["end"] - r["start"] for r in rows)
        confirmed_seconds = sum(r["end"] - r["start"] for r in confidence)
        drops = [r for r in rows if r["baseline_speaker"] is not None and not r["baseline_uncertain"]
                 and (r["uncertain"] or r["speaker"] is None)]
        summary[name] = {"words": len(rows), "word_seconds": seconds, "confident": len(confidence),
                         "confident_fraction": len(confidence) / len(rows),
                         "confident_word_seconds": confirmed_seconds,
                         "confident_word_seconds_fraction": confirmed_seconds / seconds,
                         "uncertain": sum(r["uncertain"] for r in rows),
                         "unknown": sum(r["speaker"] is None for r in rows),
                         "newly_not_confident": len(drops), "segments": len(segments),
                         "newly_not_confident_correct": None, "newly_not_confident_incorrect": None,
                         "potentially_correct_removed_bounds": [0, len(drops)],
                         "correct_confident": None, "incorrect_confident": None,
                         "speaker_accuracy_denominator": 0,
                         "che_delaem": [r for r in rows if r["human_evidence"] and r["human_evidence"].startswith("Verified same")]}
        dialogue = Dialogue.from_dict({**saved, "segments": [asdict(s) for s in segments]})
        paths = export_documents(dialogue, run / "dialogue" / name)
        summary[name]["exports"] = {kind: str(path) for kind, path in paths.items()}
    base.write(run / "speaker_words.json", all_rows)
    base.write(run / "diarization_comparison.json", summary)
    csv_rows(run / "speaker_changes.csv",
             ("word", "start", "end", "regular_each", "exclusive_each", "simultaneous_s", "D0_ID", "D0_uncertain",
              "D1_ID", "D1_uncertain", "D2_ID", "D2_uncertain", "reason", "human_evidence"),
             ((x["text"], x["start"], x["end"], x["regular"]["fractions"], x["exclusive"]["fractions"],
               x["regular"]["simultaneous"], x["speaker"], x["uncertain"], y["speaker"], y["uncertain"],
               z["speaker"], z["uncertain"], y["reason"], x["human_evidence"])
              for x, y, z in zip(*(all_rows[name] for name in labels), strict=True)))


def inference(run, name):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    settings = base.read(run / "preflight.json")
    base.require(settings["comparable"], "Full baseline conditions not verified")
    variant = name.removeprefix("repeat_")
    wav = run / f"{variant}.wav"
    evidence = base.read(run / "transforms.json")["variants"][variant]
    base.require(evidence["sha256"] == base.digest(wav) and evidence["samples"] == 960000, "Input drift")
    base.run_asr(run, name, wav, 0)


def finalize(run):
    before = base.read(run / "protected_before.json")
    after = {name: base.digest(Path(name)) for name in before}
    base.write(run / "protected_after.json", after)
    base.require(before == after, "Protected inputs changed")
    preflight = base.read(run / "preflight.json")
    base.require(all(base.digest(Path(name)) == checksum for name, checksum in preflight["assets"].items()),
                 "Weight assets changed")
    scores = {}
    names = ["baseline"] + sorted(p.name.removesuffix("_raw.json") for p in run.glob("*_raw.json"))
    for name in names:
        origin = PREVIOUS if name == "baseline" else run
        metric = origin / f"{name}_score.json"
        if not metric.exists():
            scores[name] = base.read(origin / f"{name}_not_evaluable.json")
            continue
        result = base.read(metric)["text_evaluation"]
        rows = base.read(origin / f"{name}_hypothesis.json")["segments"]
        vad = (preflight["baseline_vad"]["speech_chunks_seconds"] if name == "baseline" else
               [{k: v / RATE for k, v in span.items()}
                for span in base.read(run / f"{name}_raw.json")["vad_observation"]["speech_chunks_samples"]])
        scores[name] = {"score": result, "vad": vad, "target": base.neighborhood(rows, base.AREA),
                        "left": base.neighborhood(rows, (23, base.AREA[0])),
                        "right": base.neighborhood(rows, (base.AREA[1], 37.5))}
    base.write(run / "asr_comparison.json", scores)
    base.write(run / "manifest.json", {"versions": preflight["versions"], "model_assets": preflight["assets"],
               "python": preflight["python"], "protected_files_unchanged": len(after),
               "diagnostic_sha256": {str(p): base.digest(p) for p in [
                   Path(__file__), Path("tests/test_uncertainty_amplitude.py")]},
               "result_sha256": {p.name: base.digest(p) for p in sorted(run.iterdir())
                                 if p.is_file() and p.suffix in {".json", ".wav", ".csv", ".png"}}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    handlers = {"prepare": prepare, "diarization": diarization_replay, "preflight": base.preflight,
                "finalize": finalize}
    if args.phase in handlers:
        handlers[args.phase](args.run)
    elif args.phase.removeprefix("repeat_") in {"G1", "G2", "E1", "E2"}:
        inference(args.run, args.phase)
    else:
        parser.error("Unknown phase")
    print(f"{args.phase}: {args.run}")


if __name__ == "__main__":
    main()
