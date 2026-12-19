"""Locate corpus errors and replay original alignment policies on the frozen run."""
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
import sys
from unittest.mock import patch

from diagnose_asr_coverage import read, require, write
from diagnose_uncertainty_amplitude import change_assignment, coverage
from quality_evaluation import normalize
from speaker_cpwer import cpwer
from veche_metrics import active_cells, der_components, optimal_options


def tokens(rows):
    result = []
    for i, row in enumerate(rows):
        words = row.get("words") or []
        text = normalize(row["text"]).split()
        timed = [(token, w) for w in words for token in normalize(w.get("word", w.get("text"))).split()]
        if [t for t, _ in timed] != text:
            timed = [(t, None) for t in text]
        for token, word in timed:
            result.append({"token": token, "segment_index": i, "word": word})
    return result


def retain(chunks, begin, end):
    return sum(max(0, min(end, c["end"]) - max(begin, c["start"])) for c in chunks)


def temporal_support(token, replica):
    word = token["word"]
    return bool(word and replica["start"] <= word["start"] < word["end"] <= replica["end"])


def stream_changes(reference, runs, options):
    opts = [options[k] for k in ("G0","G1")]
    recovery, loss, substitutions, timing, alternatives = [], [], [], [], Counter()
    for i, (a,b) in enumerate(zip(*opts,strict=True)):
        ref = reference[i]
        if len(a) != 1 or len(b) != 1:
            alternatives["unresolved_optimal_alignment"] += 1
            continue
        op0, j0 = a[0]
        op1, j1 = b[0]
        w0 = runs["G0"][j0] if j0 is not None else None
        w1 = runs["G1"][j1] if j1 is not None else None
        record = {"reference_index":i,"replica_id":ref["replica_id"],"token":ref["token"],
                  "G0_edit":op0,"G1_edit":op1,"G0":w0,"G1":w1,
                  "G0_in_reference_turn": bool(w0 and temporal_support(w0,ref)),
                  "G1_in_reference_turn": bool(w1 and temporal_support(w1,ref))}
        if op0 != "M" and op1 == "M":
            recovery.append(record)
        if op0 == "M" and op1 != "M":
            loss.append(record)
        if op1 == "S" and (op0 != "S" or w0["token"] != w1["token"]):
            substitutions.append(record)
        if op0 == op1 == "M" and w0["word"] and w1["word"]:
            start = w1["word"]["start"] - w0["word"]["start"]
            end = w1["word"]["end"] - w0["word"]["end"]
            timing.append({**record, "start_delta":start,"end_delta":end})
    return {"recoveries_invariant_lexical":recovery,"losses_invariant_lexical":loss,
            "different_substitutions_invariant":substitutions,"same_tokens_with_times":len(timing),
            "timing_changed":sum(abs(x["start_delta"])>1e-10 or abs(x["end_delta"])>1e-10 for x in timing),
            "timing_max_abs_start":max((abs(x["start_delta"]) for x in timing),default=None),
            "timing_max_abs_end":max((abs(x["end_delta"]) for x in timing),default=None),
            "time_pairs":timing, **alternatives}


def turn_details(rows, runs, options, observations, raw, dialogues):
    result = []
    cursor = 0
    for row in rows:
        stop = cursor + len(normalize(row["text"]).split())
        part = {"replica_id":row["replica_id"],"reference_text":row["text"],"reference_speaker":row["speaker"],
                "start":row["start"],"end":row["end"],"reference_words":stop-cursor}
        for name, stream in runs.items():
            a = Fraction(row["start_original"])*16000
            b = Fraction(row["end_original"])*16000
            retained = retain(observations[name]["chunks"],a,b)
            local = options[name][cursor:stop]
            indices = sorted({stream[j]["segment_index"] for items in local for _,j in items if j is not None})
            possible = [{"index":i,"start":raw[name][i]["start"],"end":raw[name][i]["end"],"text":raw[name][i]["text"]}
                        for i in indices]
            overlap = [x for x in dialogues[name]["segments"] if x["start"]<row["end"] and x["end"]>row["start"]]
            assigned = [{"start":x["start"],"end":x["end"],"speaker":x["speaker"],"text":x["text"]} for x in overlap]
            if any(len(x)!=1 for x in local):
                status = "AMBIGUOUS_OPTIMAL_EDITS"
            elif any(x[0][0]!="M" for x in local):
                status = "RAW_REFERENCE_EDIT"
            elif all(temporal_support(stream[x[0][1]],row) for x in local):
                status = "TEXT_MATCH_AND_MODEL_TIMES_INSIDE_TURN"
            else:
                status = "TEXT_MATCH_TIMING_NOT_VERIFIED"
            part[name] = {"covered_samples":float(retained),"total_samples":float(b-a),"full_vad_coverage":retained==b-a,
                          "status":status,"raw_candidates":possible,"overlapping_dialogue_replicas":assigned,
                          "optimal_options":local}
        result.append(part)
        cursor = stop
    return result


def replay_policies(reference_words, ref_turns, original_transcription, dialogue, der_map, word_options, raw_tokens):
    from src.models import Turn, Word, TranscriptSegment
    from src import alignment
    regular = [Turn(**x) for x in dialogue["diarization"]]
    exclusive = [Turn(**x) for x in dialogue["exclusive_diarization"]]
    segments = [TranscriptSegment(**{**s,"words":[Word(**w) for w in s["words"]]})
                for s in original_transcription["segments"]]
    settings = dialogue["metadata"]["settings"]
    expected_by_time = defaultdict(list)
    for r, match in zip(reference_words,word_options,strict=True):
        if len(match)!=1 or match[0][0]!="M":
            continue
        item = raw_tokens[match[0][1]]
        if not temporal_support(item,r):
            continue
        w = item["word"]
        if sum(t["start"]<=w["start"]<w["end"]<=t["end"] for t in ref_turns)!=1:
            continue
        if any(t["speaker"]!=r["speaker"] and t["start"]<w["end"] and t["end"]>w["start"] for t in ref_turns):
            continue
        expected_by_time[item["token"],w["start"],w["end"]].append(r["speaker"])
    original_assign = alignment.assign
    all_runs, replayed = {}, {}
    clean_words = Counter((token, w.start,w.end) for x in segments for w in x.words
                          for token in normalize(w.text).split())
    for name in ("D0","D1","D2"):
        words = []
        def assign(item, turns, threshold):
            speaker, uncertain = original_assign(item, turns, threshold)
            if not isinstance(item,Word):
                return speaker, uncertain
            geometry = coverage(item.start,item.end,dialogue["diarization"])
            chosen, flag, reason = change_assignment(speaker,uncertain,geometry,name)
            accepted = []
            for token in normalize(item.text).split():
                key = (token,item.start,item.end)
                candidates = expected_by_time[key]
                if len(candidates)==1 and clean_words[key]==1:
                    accepted.extend(candidates)
            mapped = der_map.get(chosen)
            words.append({**asdict(item),"speaker":chosen,"uncertain":flag,"reason":reason,
                          "verified_token_speakers":accepted,"mapped_reference_speaker":mapped,
                          "before_speaker":speaker,"before_uncertain":uncertain})
            return chosen, flag
        with patch.object(alignment,"assign",assign):
            output = [asdict(x) for x in alignment.align(segments,regular,exclusive,
                                                       settings["merge_gap"],settings["min_speaker_coverage"])]
        replayed[name] = output
        all_runs[name] = words
    require(replayed["D0"] == dialogue["segments"], "D0 replay differs from saved production")
    def payload(rows):
        return [(w["start"],w["end"],w["text"]) for w in rows]
    metrics = {}
    for name, words in all_runs.items():
        previous = all_runs["D0"]
        require(payload(words)==payload(previous) and normalize(" ".join(r["text"] for r in replayed[name]))
                == normalize(" ".join(r["text"] for r in replayed["D0"])), "Replay lost text or word timing")
        confidence = Counter()
        changes = Counter()
        for word, before in zip(words,previous,strict=True):
            confident = word["speaker"] is not None and not word["uncertain"]
            originally_confident = before["speaker"] is not None and not before["uncertain"]
            for speaker in word["verified_token_speakers"]:
                if confidently_mapped := confident and word["mapped_reference_speaker"] == speaker:
                    confidence["correct_confident"] += 1
                elif confident and not confidently_mapped:
                    confidence["wrong_confident"] += 1
                elif word["speaker"] is None:
                    confidence["unknown"] += 1
                else:
                    confidence["uncertain_with_id"] += 1
                if originally_confident and not confident:
                    changes["removed_correct" if before["mapped_reference_speaker"]==speaker else "removed_wrong"] += 1
        assessed = sum(confidence.values())
        assessed_conf = confidence["correct_confident"] + confidence["wrong_confident"]
        n_conf = sum(w["speaker"] is not None and not w["uncertain"] for w in words)
        metrics[name] = {"word_entries":len(words),"confident_word_entries":n_conf,
              "unknown_word_entries":sum(w["speaker"] is None for w in words),
              "uncertain_word_entries":sum(w["uncertain"] for w in words),
              "changed_word_entries":sum((a["speaker"],a["uncertain"])!=(b["speaker"],b["uncertain"])
                                      for a,b in zip(words,previous,strict=True)),
              "dual_regular_coverage":sum(w["reason"]=="dual_regular_coverage" for w in words),
              "confident_coverage":n_conf/len(words) if words else None, "replica_count":len(replayed[name]),
              "conditional_assessed_tokens":assessed, "conditional":{k:confidence[k] for k in
                 ("correct_confident","wrong_confident","unknown","uncertain_with_id")},
              "conditional_confident_error_rate":confidence["wrong_confident"]/assessed_conf if assessed_conf else None,
              "conditional_confident_coverage":assessed_conf/assessed if assessed else None,
              "conditional_transitions":{k:changes[k] for k in ("removed_correct","removed_wrong")},
              "cpWER":{"standard":cpwer(ref_turns,replayed[name]),
                       "strict":cpwer(ref_turns,replayed[name],unknown_policy="unmatched_insertions")}}
    return {"metrics":metrics,"words":all_runs,"dialogues":replayed,
            "mapping_model_to_reference":der_map,"same_word_text_and_timestamps":True}


def analyze(run):
    out = run/"diagnostics"
    out.mkdir()
    ref = read(run/"reference.json")
    rows = ref["utterances"]
    ref_tokens = [{**r,"token":t} for r in rows for t in normalize(r["text"]).split()]
    ts = [x["token"] for x in ref_tokens]
    obs, raw, transcription, dialogue, options, streams, metric = ({ } for _ in range(7))
    for k, d in (("G0","baseline"),("G1","amplitude_comparison")):
        place = run/d
        obs[k] = read(place/"transcription.observation.json")
        transcription[k] = read(place/"transcription.json")
        raw[k] = transcription[k]["raw_segments"]
        streams[k] = tokens(raw[k])
        dialogue[k] = read(Path(read(place/"completed.json")["exports"]["json"]["path"]))
        metric[k] = read(run/"metrics"/f"{k}.json")
        actual = [x["token"] for x in streams[k]]
        require(actual == metric[k]["WER_CER"]["raw"]["normalized"]["hypothesis"].split(),"Token indexing differs")
        options[k] = optimal_options(ts,actual)
    va, vb = (obs[k]["chunks"] for k in ("G0","G1"))
    common = sum(retain(vb,c["start"],c["end"]) for c in va)
    sizes = {k:v["compact_samples"] for k,v in obs.items()}
    write(out/"vad.json", {"G0":va,"G1":vb,"samples":sizes,"shared_samples":common,
            "G0_only":sizes["G0"]-common,"G1_only":sizes["G1"]-common,
            "windows":[{"G0_seek":a["seek_frames"],"G1_seek":b["seek_frames"],
                     "same_geometry":a["original_spans_samples"]==b["original_spans_samples"],
                     "same_prompt":a["prompt_tokens"]==b["prompt_tokens"],
                     "same_features":a["encoder_input"]==b["encoder_input"],
                     "same_tokens":a["generated_tokens"]==b["generated_tokens"]}
                  for a,b in zip(obs["G0"]["windows"],obs["G1"]["windows"])]})
    change = stream_changes(ref_tokens,streams,options)
    # Reverse the sequence roles to classify guaranteed insertions vs alignment alternatives.
    for k in ("G0","G1"):
        reverse = optimal_options([x["token"] for x in streams[k]],ts)
        change[k+"_invariant_insertions"] = [t for t,x in zip(streams[k],reverse,strict=True) if x==[("D",None)]]
    write(out/"word_changes.json",change)
    all_rows = turn_details(rows,streams,options,obs,raw,dialogue)
    write(out/"replica_errors.json",all_rows)
    write(out/"short_replies.json",[r for r in all_rows if r["reference_words"]<=3])
    mapping = [(r["reference"],r["hypothesis"]) for r in metric["G0"]["DER"]["mapping"]]
    d012 = replay_policies(ref_tokens,rows,transcription["G0"],dialogue["G0"],dict((b,a) for a,b in mapping),
                          options["G0"],streams["G0"])
    write(out/"D012.json",d012)
    windows = []
    regular = dialogue["G0"]["diarization"]
    duration = dialogue["G0"]["duration"]
    for a in range(0,int(duration)+1,30):
        b = min(a+30,duration)
        cells = list(active_cells(rows,regular,[[a,b]]))
        counts = [{k:sum(float(dt) for dt,r,h in cells if k in (r,h)[i])
                   for k in sorted(set().union(*(cell[i+1] for cell in cells)))} for i in range(2)]
        values = der_components(cells,mapping)
        windows.append({"start":a,"end":b, "DER_components_fixed_mapping":values,
                        "reference_seconds_by_ID":counts[0],"model_seconds_by_ID":counts[1],
                        "G0_intersecting_segments":sum(s["start"]<b and s["end"]>a for s in raw["G0"]),
                        "G1_intersecting_segments":sum(s["start"]<b and s["end"]>a for s in raw["G1"])})
    write(out/"stability.json",windows)
    comparisons = {}
    aligned = {k:tokens(d["segments"]) for k,d in dialogue.items()}
    options_aligned = {k:optimal_options(ts,[t["token"] for t in stream]) for k,stream in aligned.items()}
    for i,(l,r) in enumerate(zip(options_aligned["G0"],options_aligned["G1"],strict=True)):
        if len(l)==len(r)==1 and l[0][0]==r[0][0]=="M":
            a = aligned["G0"][l[0][1]]; b = aligned["G1"][r[0][1]]
            if temporal_support(a,ref_tokens[i]) and temporal_support(b,ref_tokens[i]):
                p0 = dialogue["G0"]["segments"][a["segment_index"]]
                p1 = dialogue["G1"]["segments"][b["segment_index"]]
                if p0["speaker"] != p1["speaker"] or p0["uncertain"] != p1["uncertain"]:
                    comparisons[str(i)] = {"reference":ref_tokens[i],"G0":a,"G1":b,
                      "G0_ID":p0["speaker"],"G1_ID":p1["speaker"],"G0_uncertain":p0["uncertain"],"G1_uncertain":p1["uncertain"]}
    write(out/"assignment_changes_G0_G1.json",comparisons)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
