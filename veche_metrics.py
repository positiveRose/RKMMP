"""Exact corpus metrics for a hash-bound, published turn reference."""
from collections import Counter
import itertools
from fractions import Fraction
from pathlib import Path
import re
import sys

import quality_evaluation as q
from diagnose_asr_coverage import digest, read, require, write
from speaker_cpwer import cpwer
from veche_trial import assert_admitted


def compact_alignment(reference, hypothesis):
    """Exact Levenshtein, two rolling cost/count rows and one byte per backtrack cell."""
    n, m = len(reference), len(hypothesis)
    previous = list(range(m+1))
    ways = [1] * (m+1)
    edges = [bytearray(b"I" * (m+1))]
    for i, token in enumerate(reference, 1):
        costs = [i] + [0] * m
        counts = [1] + [0] * m
        steps = bytearray(m + 1)
        steps[0] = ord("D")
        for j, candidate in enumerate(hypothesis, 1):
            equal = token == candidate
            diagonal = previous[j-1] + (not equal)
            deletion = previous[j] + 1
            insertion = costs[j-1] + 1
            cost = min(diagonal, deletion, insertion)
            costs[j] = cost
            counts[j] = min(2, ((ways[j-1] if diagonal == cost else 0)
                               + (ways[j] if deletion == cost else 0)
                               + (counts[j-1] if insertion == cost else 0)))
            steps[j] = (ord("M" if equal else "S") if diagonal == cost else
                        ord("D") if deletion == cost else ord("I"))
        previous, ways = costs, counts
        edges.append(steps)
    total = previous[m]
    i, j = n, m
    trace = []
    counts = dict.fromkeys("SDI", 0)
    while i or j:
        op = chr(edges[i][j])
        a = i-1 if op != "I" else None
        b = j-1 if op != "D" else None
        trace.append({"op": op, "reference_index": a, "hypothesis_index": b,
                      "reference": reference[a] if a is not None else None,
                      "hypothesis": hypothesis[b] if b is not None else None})
        if op != "M":
            counts[op] += 1
        i -= op != "I"
        j -= op != "D"
    require(sum(counts.values()) == total, "Compact alignment trace differs from matrix distance")
    return {"status": "EVALUATED" if n else "NOT_EVALUABLE",
            "reason": None if n else "EMPTY_REFERENCE", **counts, "numerator": total, "denominator": n,
            "value": total/n if n else None, "alignment": trace[::-1],
            "optimal_alignment_ambiguous": ways[m] > 1,
            "component_limitation": "S/D/I describe the retained optimal alignment; other optimal decompositions may exist"}


def text_score(reference, hypothesis):
    if re.search(r"\[[^\]]*\]", reference) or re.search(r"\[[^\]]*\]", hypothesis):
        return q.unavailable("UNCERTAIN_OR_MARKED_TEXT: bracket spans require review")
    r, h = q.normalize(reference), q.normalize(hypothesis)
    sequences = {"WER": (r.split(), h.split()), "CER": (list(r.replace(" ", "")), list(h.replace(" ", "")))}
    result = {"original": {"reference": reference, "hypothesis": hypothesis},
              "normalized": {"reference": r, "hypothesis": h}, "normalization": q.NORMALIZATION}
    for metric, (left, right) in sequences.items():
        cells = (len(left)+1) * (len(right)+1)
        score = (q.alignment if cells <= q.LIMIT else compact_alignment)(left, right)
        result[metric] = {**score, "hypothesis_length": len(right), "matrix_cells": cells,
                          "algorithm": "project alignment" if cells <= q.LIMIT else "exact rolling rows + byte trace"}
    result["status"] = "EVALUATED" if all(result[k]["status"] == "EVALUATED" for k in sequences) else "NOT_EVALUABLE"
    return result


def edit_grid(ref, hyp):
    rows = [list(range(len(hyp)+1))]
    for i, token in enumerate(ref, 1):
        last = rows[-1]
        row = [i]
        for j, item in enumerate(hyp, 1):
            row.append(min(last[j-1]+(item != token), last[j]+1, row[-1]+1))
        rows.append(row)
    return rows


def optimal_options(ref, hyp):
    """All reachable per-reference edits among optimal word alignments."""
    front = edit_grid(ref, hyp)
    back = edit_grid(ref[::-1], hyp[::-1])
    n, m = len(ref), len(hyp)
    cost = front[-1][-1]
    result = []
    for i, token in enumerate(ref):
        options = set()
        for j in range(m+1):
            if front[i][j] + 1 + back[n-i-1][m-j] == cost:
                options.add(("D", None))
            if j < m and front[i][j] + (token != hyp[j]) + back[n-i-1][m-j-1] == cost:
                options.add(("M" if token == hyp[j] else "S", j))
        result.append(sorted(options))
    return result


def full_text(rows, residual=()):
    return " ".join(row["text"] for row in itertools.chain(rows, residual))


def active_cells(reference, hypothesis, uem):
    def as_interval(item):
        return Fraction(str(item["start"])), Fraction(str(item["end"])), item["speaker"]
    r, h = [[as_interval(x) for x in turns] for turns in (reference, hypothesis)]
    for start, end in uem:
        a, b = Fraction(str(start)), Fraction(str(end))
        boundaries = sorted({a, b, *(t for l,z,_ in r+h for t in (l,z) if a < t < b)})
        for left, right in zip(boundaries,boundaries[1:]):
            middle = (left+right)/2
            yield (right-left, {s for l,z,s in r if l<=middle<z}, {s for l,z,s in h if l<=middle<z})


def der_components(cells, pairs):
    totals = [0,0,0,0]
    for span, r, h in cells:
        correct = sum(a in r and b in h for a,b in pairs)
        increments = (max(0,len(r)-len(h)), max(0,len(h)-len(r)), min(len(r),len(h))-correct, len(r))
        totals = [total + x * span for total,x in zip(totals,increments,strict=True)]
    return dict(zip(("MISS","FA","CONF","TOTAL"), map(float, totals),strict=True))


def independent_der(reference, hypothesis, uem, derivation):
    cells = list(active_cells(reference,hypothesis,uem))
    pairs = [(r["reference"],r["hypothesis"]) for r in derivation["mapping"]]
    result = der_components(cells,pairs)
    require(all(abs(derivation[key]-value)<1e-10 for key,value in result.items()), "DER independent components differ")
    r = sorted(set().union(*(row[1] for row in cells)))
    h = sorted(set().union(*(row[2] for row in cells)))
    k = max(len(r),len(h))
    require(k <= 7, "Independent exhaustive check supports up to 7 clusters")
    r += [None] * (k-len(r))
    h += [None] * (k-len(h))
    scores = [der_components(cells,list(zip(r,perm,strict=True)))["CONF"] for perm in itertools.permutations(h)]
    require(abs(min(scores)-result["CONF"]) < 1e-10, "DER mapping is not optimal")
    return {**result, "permutations": len(scores), "optimal_conf": min(scores)}


def export_diagnostics(dialogue, completed, audio):
    from docx import Document
    from src.models import Dialogue
    from src.document_export import plain_text
    paths = {k:Path(v["path"]) for k,v in completed["exports"].items()}
    require(all(digest(paths[k]) == v["sha256"] for k,v in completed["exports"].items()),"Export hash drift")
    d = Dialogue.from_dict(dialogue)
    text = plain_text(d)
    require(paths["txt"].read_text(encoding="utf-8") == text
            and "\n".join(p.text for p in Document(paths["docx"]).paragraphs) == "\n".join(text.splitlines()),
            "Exports do not agree")
    return {"exports_agree": True, "replicas": len(d.segments), "regular":len(d.diarization),
            "exclusive":len(d.exclusive_diarization),"speakers":len(d.speakers),
            "diagnostic_codes":dict(Counter(r["code"] for r in d.metadata["alignment_diagnostics"])),
            "unknown_segments":sum(s.speaker is None for s in d.segments),
            "uncertain_segments":sum(s.uncertain for s in d.segments),
            "unaligned":len(audio["unaligned_segments"]), "warnings":d.metadata["warnings"],
            "unknown_tokens":sum(len(q.normalize(s.text).split()) for s in d.segments if s.speaker is None),
            "uncertain_tokens":sum(len(q.normalize(s.text).split()) for s in d.segments if s.uncertain)}


def evaluate(run):
    assert_admitted(run)
    out = run/"metrics"
    out.mkdir()
    reference = q.load(run/"reference.json")
    authority = q.load(run/"admission.json")
    text = reference["evaluation_units"][0]["text"]
    valid_issues = {"NO_COMPLETE_VERIFIED_HUMAN_SPEAKER_TIMELINE","NO_VERIFIED_UEM"}
    diarizations = []
    for label, place in (("G0","baseline"),("G1","amplitude_comparison")):
        folder = run/place
        complete = read(folder/"completed.json")
        dialogue = read(Path(complete["exports"]["json"]["path"]))
        transcription = read(folder/"transcription.json")
        audio = transcription["raw_segments"]
        residual = transcription["unaligned_segments"]
        stages = {"raw": audio, "cleaned": transcription["segments"], "dialogue": dialogue["segments"]}
        metrics = {}
        for stage, rows in stages.items():
            hypothesis = full_text(rows, residual if stage != "raw" else ())
            scores = text_score(text, hypothesis)
            if stage != "raw" and residual:
                scores = q.unavailable("UNTIMED_RESIDUAL_ORDER_NOT_VERIFIED")
            metrics[stage] = scores
        require(authority["uem"] == reference["uem"] and dialogue["duration"] == reference["recording_duration"],
                "Corpus UEM and hypothesis do not share the full recording timeline")
        h = {**dialogue, "recording_sha256": authority["recording_sha256"]}
        checks = q.diarization_readiness(reference, h)
        require(not (set(checks["reasons"]) - valid_issues), f"Invalid corpus DER data {checks['reasons']}")
        require(all(q.interval(t["start"],t["end"]) and t["end"] <= h["duration"] for t in reference["speaker_turns"]),
                "Bad corpus reference time")
        result = q.der(reference["speaker_turns"], dialogue["diarization"], authority["uem"])
        verify = independent_der(reference["speaker_turns"], dialogue["diarization"], authority["uem"], result)
        diarizations.append(result)
        result = {**result, "independent_check": verify, "authority":authority, "scorer_version":q.VERSION,
                  "hypothesis_sha256":complete["exports"]["json"]["sha256"]}
        if residual:
            streams = {"status":"NOT_EVALUABLE","reason":"UNTIMED_RESIDUAL_ORDER_NOT_VERIFIED"}
        else:
            streams = {"standard":cpwer(reference["utterances"], dialogue["segments"]),
                       "strict":cpwer(reference["utterances"], dialogue["segments"],unknown_policy="unmatched_insertions")}
        write(out/f"{label}.json", {"WER_CER":metrics, "DER":result, "cpWER":streams,
              "export_checks":export_diagnostics(dialogue, complete, transcription),
              "scope":{"whole_recording":True,"UEM":authority["uem"],"reference_sha256":authority["reference_sha256"],
                       "transcription_sha256":digest(folder/"transcription.json"),
                       "dialogue_sha256":complete["exports"]["json"]["sha256"]}})
    require(diarizations[0] == diarizations[1], "G1 changed regular diarization or DER")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
