"""Independent cpWER calculation for one admitted recording."""
from collections import defaultdict

from diarization_der import maximum_assignment
from quality_evaluation import alignment, interval, normalize


VERSION = "1.0.0"
UNKNOWN = "UNKNOWN"


def speaker_streams(rows, *, reference=False):
    """Use whole utterances in start order, with stable input order at equal starts."""
    rows = list(rows)
    streams = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict) or not interval(row.get("start"), row.get("end")):
            raise ValueError("cpWER input row requires a valid start and end")
        if "speaker" not in row:
            raise ValueError("cpWER input row requires an explicit speaker, possibly null")
    for row in sorted(rows, key=lambda row: row["start"]):
        speaker = row["speaker"]
        if speaker is None and not reference:
            speaker = UNKNOWN
        if not isinstance(speaker, str) or not speaker or speaker != speaker.strip():
            raise ValueError("Invalid cpWER speaker ID")
        if speaker.upper() == UNKNOWN:
            if reference or speaker != UNKNOWN:
                raise ValueError("UNKNOWN is reserved for an unassigned hypothesis stream")
        text = row["text"]
        tokens = normalize(text).split()
        if tokens:
            streams[speaker].extend(tokens)
    return dict(streams)


def cpwer(reference_rows, hypothesis_rows, *, unknown_policy="separate_stream"):
    """Match complete token streams. The optional fixed-insertions policy is nonstandard."""
    if unknown_policy not in {"separate_stream", "unmatched_insertions"}:
        raise ValueError("Unsupported cpWER UNKNOWN policy")
    reference = speaker_streams(reference_rows, reference=True)
    hypothesis = speaker_streams(hypothesis_rows)
    n = sum(map(len, reference.values()))
    m = sum(map(len, hypothesis.values()))
    unknown_count = len(hypothesis.get(UNKNOWN, ()))
    hypothesis_sizes = {key: len(value) for key, value in hypothesis.items()}
    fixed = hypothesis.pop(UNKNOWN, []) if unknown_policy == "unmatched_insertions" else []
    people, clusters = sorted(reference), sorted(hypothesis)
    size = max(len(people), len(clusters))
    people += [None] * (size - len(people))
    clusters += [None] * (size - len(clusters))
    results = [[alignment(reference.get(p, []), hypothesis.get(c, [])) for c in clusters] for p in people]
    result = {"version": VERSION, "unknown_policy": unknown_policy, "denominator": n,
              "hypothesis_word_count": m, "unknown_word_count": unknown_count,
              "reference_stream_sizes": {key: len(value) for key, value in reference.items()},
              "hypothesis_stream_sizes": hypothesis_sizes,
              "fixed_unknown_insertions": len(fixed), "value": None}
    if any(entry["numerator"] is None for row in results for entry in row):
        return {**result, "status": "NOT_EVALUABLE", "reason": "ALIGNMENT_RESOURCE_LIMIT",
                "numerator": None, "S": None, "D": None, "I": None, "mapping": None}

    cost = [[item["numerator"] for item in row] for row in results]
    if size:
        # All weights must be positive, since acoustic assignment drops zero-weight pairs.
        offset = 1 + max(max(row) for row in cost)
        pairs = maximum_assignment([[offset - d for d in row] for row in cost])
    else:
        pairs = []
    chosen = [{"reference": people[i], "hypothesis": clusters[j], "score": results[i][j]}
              for i, j in pairs]
    counts = {op: sum(pair["score"][op] for pair in chosen) for op in "SDI"}
    counts["I"] += len(fixed)
    numerator = sum(counts.values())
    if (len(pairs) != size or sum(pair["score"]["denominator"] for pair in chosen) != n
            or sum(sum(step["op"] != "D" for step in pair["score"]["alignment"]) for pair in chosen)
            + len(fixed) != m):
        raise RuntimeError("cpWER assignment lost tokens")
    return {**result, **counts, "status": "EVALUATED" if n else "NOT_EVALUABLE",
            "reason": None if n else "EMPTY_REFERENCE", "numerator": numerator,
            "value": numerator / n if n else None, "mapping": chosen,
            "cost_matrix": {"reference": people, "hypothesis": clusters, "distances": cost}}
