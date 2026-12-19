"""Validate and stage a paired Veche Bench reference."""
import argparse
from array import array
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
import sys
import wave

from quality_evaluation import fingerprint, load, normalize


VERSION = "1.0.0"
REPOSITORY = "artem-tish/veche-bench"
VARIANT = "data_simple"
MEETING = "2-one-to-one"
DATASET_URL = f"https://huggingface.co/datasets/{REPOSITORY}"
FILES_URL = f"{DATASET_URL}/resolve/main/{VARIANT}/{MEETING}"


def pcm_statistics(path):
    with wave.open(str(path), "rb") as stream:
        rate, frames, channels, width, codec = (
            stream.getframerate(), stream.getnframes(), stream.getnchannels(),
            stream.getsampwidth(), stream.getcomptype())
        if (rate, channels, width, codec) != (16000, 1, 2, "NONE") or frames <= 0:
            raise ValueError("Expected nonempty 16 kHz mono PCM16 WAV")
        payload = stream.readframes(frames)
        if len(payload) != frames * width:
            raise ValueError("WAV PCM is truncated")
    samples = array("h", payload)
    if sys.byteorder == "big":
        samples.byteswap()
    minimum, maximum = min(samples), max(samples)
    peak = max(abs(minimum), abs(maximum))
    rms = math.sqrt(sum(x * x for x in samples) / frames)
    dbfs = lambda value: 20 * math.log10(value / 32768) if value else None
    return {**fingerprint(path), "bytes": path.stat().st_size, "encoding": "signed PCM16 LE",
            "sample_rate_hz": rate, "channels": channels, "bits_per_sample": width * 8,
            "samples": frames, "duration_seconds": float(Decimal(frames) / rate),
            "min_sample": minimum, "max_sample": maximum, "peak_pcm": peak, "rms_pcm": rms,
            "peak_dbfs": dbfs(peak), "rms_dbfs": dbfs(rms),
            "negative_rail_samples": samples.count(-32768), "positive_rail_samples": samples.count(32767),
            "listened": False}


def seconds(value):
    try:
        result = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("Invalid annotation timestamp") from exc
    if not result.is_finite():
        raise ValueError("Nonfinite annotation timestamp")
    return result


def read_annotation(path, duration):
    """Time units are supplied by the separately verified pair evidence."""
    records, ids, duplicates = [], set(), set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        required = {"start", "end", "speaker_id", "text"}
        if not required.issubset(columns) or len(columns) != len(set(columns)):
            raise ValueError("CSV requires unique column names and text, speaker_id, start, end")
        id_field = "replica_idx" if "replica_idx" in columns else "replica_id"
        for index, row in enumerate(reader):
            if None in row or None in row.values():
                raise ValueError(f"CSV record {index}: wrong number of fields")
            speaker_id, text = row["speaker_id"], row["text"]
            replica_id = row.get(id_field)
            if not speaker_id.strip() or speaker_id != speaker_id.strip() or not normalize(text):
                raise ValueError(f"CSV record {index}: blank text or invalid speaker_id")
            if replica_id is not None:
                if not replica_id.strip() or replica_id in ids:
                    raise ValueError(f"CSV record {index}: blank or repeated {id_field}")
                ids.add(replica_id)
            begin, end = seconds(row["start"]), seconds(row["end"])
            if not 0 <= begin < end <= duration or float(begin) >= float(end):
                raise ValueError(f"CSV record {index}: interval outside WAV or not positive")
            key = (speaker_id, begin, end, text)
            if key in duplicates:
                raise ValueError(f"CSV record {index}: repeated annotation")
            duplicates.add(key)
            records.append((index, begin, end, row))
    if not records:
        raise ValueError("CSV has no annotation rows")
    return columns, records


def interval_summary(records, duration):
    events = defaultdict(Counter)
    for _, start, end, row in records:
        speaker = row["speaker_id"]
        events[start][speaker] += 1
        events[end][speaker] -= 1
    active = Counter()
    pauses, overlapping, overlapping_speakers = [], [], []
    bounds = sorted({Decimal(0), duration, *events})
    for begin, end in zip(bounds, bounds[1:]):
        active.update(events[begin])
        active = +active
        if not active:
            pauses.append((begin, end))
        if active.total() > 1:
            overlapping.append((begin, end))
        if len(active) > 1:
            overlapping_speakers.append((begin, end))

    def summary(spans):
        return {"segments_decimal_seconds": [[str(a), str(b)] for a, b in spans],
                "total_decimal_seconds": str(sum((b - a for a, b in spans), Decimal(0)))}
    return {"gaps_in_annotation": summary(pauses), "overlapping_utterances": summary(overlapping),
            "overlapping_speakers": summary(overlapping_speakers)}


def stage_reference(wav, csv_path, evidence_path, *, variant=VARIANT, meeting=MEETING, revision=None):
    """Match both local artifacts to independently supplied source evidence."""
    if variant not in {"data_simple", "data_medium"} or not re.fullmatch(r"[a-z0-9-]+", meeting):
        raise ValueError("Invalid Veche variant or meeting")
    if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("A pinned Veche revision must be a full commit SHA")
    files_url = f"{DATASET_URL}/resolve/{revision or 'main'}/{variant}/{meeting}"
    audio = pcm_statistics(wav)
    csv_file = fingerprint(csv_path)
    evidence = load(evidence_path)
    if (evidence.get("repository") != REPOSITORY or evidence.get("variant") != variant
            or evidence.get("meeting") != meeting or evidence.get("time_unit") != "seconds"
            or (revision is not None and evidence.get("revision") != revision)
            or not isinstance(evidence.get("verification_note"), str) or not evidence["verification_note"].strip()):
        raise ValueError("Expected verified source evidence for the selected Veche pair in seconds")
    for kind, file, path in (("wav", audio, wav), ("csv", csv_file, csv_path)):
        expected = f"{meeting}.{kind}"
        source = evidence.get(kind, {})
        if (not isinstance(source, dict) or path.name != expected or source.get("url") != f"{files_url}/{expected}"
                or source.get("sha256") != file["sha256"]):
            raise ValueError(f"Source evidence does not bind {kind.upper()} bytes to the selected variant")

    exact_duration = Decimal(audio["samples"]) / audio["sample_rate_hz"]
    columns, rows = read_annotation(csv_path, exact_duration)
    sources = sorted({row["speaker_id"] for _, _, _, row in rows})
    speaker_map = {source: f"V{index + 1}" for index, source in enumerate(sources)}
    id_field = "replica_idx" if "replica_idx" in columns else "replica_id"
    turns = [{"source_index": index, "replica_id": row.get(id_field), "source_speaker_id": row["speaker_id"],
              "speaker": speaker_map[row["speaker_id"]], "start": float(begin), "end": float(end),
              "start_original": row["start"], "end_original": row["end"], "text": row["text"]}
             for index, begin, end, row in rows]
    ordered = sorted(rows, key=lambda item: (item[1], item[0]))
    text = " ".join(row["text"] for _, _, _, row in ordered)
    return {
        "status": "STAGED_PENDING_CORPUS_SCORER_ADMISSION",
        "recording": wav.name, "recording_sha256": audio["sha256"], "recording_duration": audio["duration_seconds"],
        "revision_id": (f"veche-simple-{csv_file['sha256']}" if revision is None and
                        (variant, meeting) == (VARIANT, MEETING) else
                        f"veche-{variant}-{meeting}-{revision or 'unresolved'}-{csv_file['sha256']}"),
        "source": "published_corpus_reference", "human_speakers": {v: {} for v in speaker_map.values()},
        "source_speaker_map": speaker_map, "utterances": turns,
        "speaker_turns": [{key: row[key] for key in ("start", "end", "speaker")} for row in turns],
        "speaker_timeline_verified": False, "uem": [[0, audio["duration_seconds"]]], "uem_verified": False,
        "evaluation_units": [{"id": meeting, "text": text, "exact_start": 0.0, "exact_end": audio["duration_seconds"],
                              "text_verified": False, "text_complete": False, "boundaries_verified": False}],
        "provenance": {"repository": REPOSITORY, "meeting": meeting, "variant": variant,
                       "dataset_url": DATASET_URL, "license": "CC BY 4.0", "wav": audio, "csv": csv_file,
                       "pair_evidence": fingerprint(evidence_path), "pair_verification": evidence,
                       "importer_version": VERSION, "time_unit": "seconds", "user_listening_verification": False},
        "validation": {"columns": columns, "encoding": "UTF-8, optional BOM", "utterance_count": len(turns),
                       "replica_id_source_column": id_field if id_field in columns else None,
                       "speaker_counts": dict(Counter(row["speaker"] for row in turns)),
                       "source_order_chronological": rows == ordered, "assessed_source_indices": [r[0] for r in ordered],
                       **interval_summary(rows, exact_duration)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--pair-evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.csv) != bool(args.pair_evidence):
        parser.error("--csv and --pair-evidence must be specified together")
    value = stage_reference(args.wav, args.csv, args.pair_evidence) if args.csv else pcm_statistics(args.wav)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
