"""Run admitted Veche inputs through production with process-local observation."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import importlib
import inspect
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from diagnose_asr_coverage import digest, read, require, safe, write
from veche_reference import FILES_URL, MEETING, REPOSITORY, VARIANT, stage_reference

from config import INPUTS, OUTPUTS, ROOT
WAV = INPUTS / "2-one-to-one.wav"
CSV = INPUTS / "2-one-to-one.csv"
PREVIOUS = OUTPUTS / "veche_bench"
ARCHIVE = OUTPUTS / "causal_asr_der"


def admit(run):
    files = {path.suffix[1:]: {"url": f"{FILES_URL}/{path.name}", "sha256": digest(path)}
             for path in (WAV, CSV)}
    require(files["wav"]["sha256"] == read(PREVIOUS / "dataset_validation/wav.json")["sha256"],
            "Previously verified local WAV has changed")
    evidence = {"repository": REPOSITORY, "variant": VARIANT, "meeting": MEETING, "time_unit": "seconds",
                "verification_note": "User supplied the pair and specified its variant, schema and extremal timings. "
                "Local structural signatures and archived WAV hash checked. Official byte comparison unavailable.",
                "remote_byte_identity_verified": False, **files}
    write(run / "pair_evidence.json", evidence)
    ref = stage_reference(WAV, CSV, run / "pair_evidence.json")
    rows = ref["utterances"]
    require(ref["recording_duration"] == 172.218 and len(rows) == 50 and len(ref["human_speakers"]) == 2
            and [r["replica_id"] for r in rows] == [str(i) for i in range(50)]
            and (rows[0]["start"], rows[-1]["end"]) == (0.224, 171.656)
            and ref["validation"]["source_order_chronological"], "Pair failed the supplied structural signature")
    import quality_evaluation as q
    require(not q.reference_audit(ref)["conflicts"], "Imported corpus reference failed structural audit")
    write(run / "reference.json", ref)
    write(run / "admission.json", {"status": "ADMITTED_PUBLISHED_TURN_REFERENCE",
          "reference_sha256": digest(run / "reference.json"), "recording_sha256": files["wav"]["sha256"],
          "csv_sha256": files["csv"]["sha256"], "uem": ref["uem"],
          "basis": "User-attributed variant, matching structural signature and dataset card describes paired "
                   "complete meeting transcript; all 50 consecutive replicas included and pauses retained in UEM.",
          "limitations": ["Original source bytes were not independently verified over the network",
                          "Scenario/recorded speech may differ; turn spans may contain pauses",
                          "No human listening or exact reference word times"]})
    old = read(ARCHIVE / "manifest.json")
    require(all(digest(Path(p)) == value for p, value in old["model_assets"].items()), "Whisper model assets changed")
    from diagnose_asr_coverage import BASE
    diar_assets = {a["path"]: a["sha256"] for a in read(BASE/"model_asset_hashes_after.json")["assets"]
                   if a["snapshot"] != old["asr_snapshot"]}
    require(diar_assets and all(digest(Path(p)) == value for p, value in diar_assets.items()),
            "Community-1 model assets changed")
    write(run / "model_assets.json", {"whisper": old["model_assets"], "community1": diar_assets})


def assert_admitted(run):
    a = read(run / "admission.json")
    require(a["status"] == "ADMITTED_PUBLISHED_TURN_REFERENCE"
            and a["recording_sha256"] == digest(WAV) and a["csv_sha256"] == digest(CSV)
            and a["reference_sha256"] == digest(run / "reference.json"), "Corpus pair drift or denial")


def observe_asr(audio, settings, result):
    from src.runtime import configure_cuda_dlls
    configure_cuda_dlls()
    import faster_whisper
    from diagnose_fixed_vad import sample_map, project_window
    module = importlib.import_module("faster_whisper.transcribe")
    original = faster_whisper.WhisperModel
    original_vad = module.get_speech_timestamps
    state = {"windows": []}

    def vad(*args, **kwargs):
        chunks = original_vad(*args, **kwargs)
        state["chunks"] = chunks
        return chunks

    def features(ary):
        return {"sha256": sha256(ary.tobytes()).hexdigest(), "shape": ary.shape}

    class ObservedWhisper(original):
        def __init__(self, *args, **kwargs):
            t = time.perf_counter()
            super().__init__(*args, **kwargs)
            state.update(model_load_seconds=time.perf_counter()-t, device=self.model.device,
                         compute_type=self.model.compute_type)

        def encode(self, array):
            state["current_encoder_input"] = features(array)
            return super().encode(array)

        def generate_with_fallback(self, *args, **kwargs):
            loc = inspect.currentframe().f_back.f_locals
            t = time.perf_counter()
            decoded = super().generate_with_fallback(*args, **kwargs)
            state["windows"].append({"seek_frames": loc["seek"], "size_frames": loc["segment_size"],
               "prompt_tokens": list(args[1]), "previous_token_count": len(loc["previous_tokens"]),
               "generated_tokens": list(decoded[0].sequences_ids[0]),
               "avg_logprob": decoded[1], "temperature": decoded[2], "compression_ratio": decoded[3],
               "no_speech_prob": decoded[0].no_speech_prob, "generation_seconds": time.perf_counter()-t,
               "encoder_input": state.pop("current_encoder_input", None)})
            return decoded

        def transcribe(self, array, **kwargs):
            t = time.perf_counter()
            state.update(kwargs=kwargs, input_samples=len(array), float_pcm_sha256=features(array)["sha256"])
            gen, info = super().transcribe(array, **kwargs)
            def consume():
                yield from gen
                state.update(info=asdict(info), inference_seconds=time.perf_counter()-t, generator_complete=True)
            return consume(), info

    sys.argv = ["src.worker", "transcription", str(audio), str(settings), str(result), "cuda"]
    with patch.object(faster_whisper, "WhisperModel", ObservedWhisper), patch.object(module, "get_speech_timestamps", vad):
        runpy.run_module("src.worker", run_name="__main__")
    require(state.get("generator_complete") and state["device"] == "cuda" and state["compute_type"] == "float16",
            "Production ASR did not run entirely on CUDA FP16")
    spans = sample_map(state["chunks"], state["input_samples"])
    for window in state["windows"]:
        begin = window["seek_frames"] * 160
        end = begin + window["size_frames"] * 160
        window["original_spans_samples"] = project_window(spans, begin, end)
    state["compact_samples"] = spans[-1][3]
    state["input_wav_sha256"] = digest(audio)
    require(state["info"]["duration_after_vad"] == state["compact_samples"]/16000,
            "Compact duration does not match VAD map")
    write(result.with_suffix(".observation.json"), safe(state))


def worker(stage, audio, settings, result):
    if stage == "transcription":
        observe_asr(audio, settings, result)
    else:
        from baseline_regression import observe_worker
        observe_worker(stage, str(audio), str(settings), str(result), "cuda")


def run_worker(stage, audio, settings, result):
    start = time.perf_counter()
    command = [sys.executable, "-B", str(ROOT / "veche_trial.py"), "worker", stage,
               str(audio.resolve()), str(settings.resolve()), str(result.resolve())]
    with result.with_suffix(".log").open("xb") as log:
        proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    require(proc.returncode == 0 and result.is_file(), f"{stage} failed, see {result.with_suffix('.log')}")
    return time.perf_counter() - start


def baseline(run):
    assert_admitted(run)
    from config import Settings
    from src import pipeline
    out = run / "baseline"
    out.mkdir()
    t = {}
    observed_prepare = pipeline.prepare_audio
    temp = tempfile.TemporaryDirectory
    def prepare(source, work):
        start = time.perf_counter()
        audio, duration = observed_prepare(source, work)
        t["ffmpeg_seconds"] = time.perf_counter() - start
        shutil.copyfile(audio, out / "prepared.wav")
        return audio, duration

    def stage(name, audio, settings, work, warnings):
        config = out / "settings.json"
        if not config.exists():
            write(config, settings.to_dict())
        result = out / f"{name}.json"
        t[name + "_seconds"] = run_worker(name, audio, config, result)
        return read(result)

    def timed(name, original):
        def call(*args, **kwargs):
            start = time.perf_counter()
            value = original(*args, **kwargs)
            t[name + "_seconds"] = time.perf_counter() - start
            return value
        return call

    with (patch.object(pipeline, "ROOT", out.resolve()),
          patch.object(pipeline, "prepare_audio", prepare),
          patch.object(pipeline, "run_stage", stage),
          patch.object(pipeline, "align", timed("alignment", pipeline.align)),
          patch.object(pipeline, "export_documents", timed("export", pipeline.export_documents)),
          patch.object(pipeline.tempfile, "TemporaryDirectory", side_effect=lambda **kw: temp(dir=out.resolve(), **kw))):
        start = time.perf_counter()
        dialogue, paths = pipeline.process_recording(WAV.resolve(), Settings(device="cuda"))
        t["end_to_end_seconds"] = time.perf_counter() - start
    require(dialogue.metadata["transcription_device"] == dialogue.metadata["diarization_device"] == "cuda"
            and dialogue.metadata["compute_type"] == "float16", "Unexpected model backend")
    t["RTF"] = t["end_to_end_seconds"] / dialogue.duration
    write(out / "completed.json", {"exports": {k: {"path": str(v), "sha256": digest(v)} for k,v in paths.items()},
                                   "timing": t, "prepared_wav_sha256": digest(out/"prepared.wav")})


def g1(run):
    assert_admitted(run)
    import numpy as np
    from diagnose_asr_coverage import waveform
    from diagnose_uncertainty_amplitude import transformed, save_wav
    from quality_evaluation import load
    root = run / "baseline"
    completed = read(root / "completed.json")
    require(completed["prepared_wav_sha256"] == digest(root/"prepared.wav"), "Baseline prepared WAV drift")
    out = run / "amplitude_comparison"
    out.mkdir()
    before = np.frombuffer(waveform(root/"prepared.wav"), dtype="<i2")
    ratio = 10 ** (-6/20)
    after = transformed(before, ratio)
    wav = out/"G1.wav"
    save_wav(wav, after)
    require(len(after) == len(before) and np.array_equal(after, np.frombuffer(waveform(wav), dtype="<i2")),
            "G1 PCM roundtrip mismatch")
    error = float(np.max(np.abs(after - before * ratio)))
    require(error <= .500000001 and min(after) > -32768 and max(after) < 32767, "G1 clips or differs from gain")
    write(out/"pcm.json", {"gain": ratio, "rms_ratio": float(np.linalg.norm(after.astype("float64"))/
          np.linalg.norm(before.astype("float64"))), "max_quantization_error_pcm": error, "samples": len(after),
          "rate": 16000, "G0_pcm_sha256": sha256(before.tobytes()).hexdigest(),
          "G1_pcm_sha256": sha256(after.tobytes()).hexdigest(), "G1_wav_sha256": digest(wav)})
    result = out/"transcription.json"
    wall = run_worker("transcription", wav, root/"settings.json", result)
    from src.models import Dialogue, TranscriptSegment, Word
    from src.alignment import align
    from src.document_export import export_documents
    from src.diagnostics import result_diagnostics
    dialogue = Dialogue.from_dict(load(Path(completed["exports"]["json"]["path"])))
    raw = read(result)
    diagnostics = list(raw["diagnostics"])
    segments = [TranscriptSegment(s["start"],s["end"],s["text"],[Word(**w) for w in s["words"]]) for s in raw["segments"]]
    config = read(root/"settings.json")
    start = time.perf_counter()
    dialogue.segments = align(segments, dialogue.diarization, dialogue.exclusive_diarization,
                              config["merge_gap"], config["min_speaker_coverage"], diagnostics)
    align_seconds = time.perf_counter()-start
    dialogue.processed_at = datetime.now(timezone.utc).isoformat()
    dialogue.metadata = {**dialogue.metadata,
                         **result_diagnostics(raw, segments, dialogue.diarization, dialogue.duration, diagnostics),
                         "experiment": "G1, natural VAD, G0 regular/exclusive"}
    start = time.perf_counter()
    exports = export_documents(dialogue, out)
    export_seconds = time.perf_counter()-start
    g0, g1 = (read(p/"transcription.observation.json") for p in (root, out))
    for k in ("kwargs", "device", "compute_type", "input_samples"):
        require(g0[k] == g1[k], f"Different G0/G1 effective setting: {k}")
    for k in ("transcription_options","vad_options","language","duration"):
        require(g0["info"][k] == g1["info"][k], f"Different G0/G1 info: {k}")
    write(out/"completed.json", {"exports": {k: {"path":str(v.resolve()), "sha256":digest(v)} for k,v in exports.items()},
          "asr_worker_seconds":wall,"alignment_seconds":align_seconds,"export_seconds":export_seconds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["admit","baseline","g1","worker"])
    parser.add_argument("args", nargs="+")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
    if args.phase == "worker":
        stage, *paths = args.args
        worker(stage, *map(Path, paths))
    else:
        {"admit":admit, "baseline":baseline, "g1":g1}[args.phase](Path(args.args[0]))


if __name__ == "__main__":
    main()
