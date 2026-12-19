"""Interval-based acoustic DER, independent of the ML pipeline."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import isfinite


def valid_interval(start, end):
    try:
        return (type(start) in (float, int) and type(end) in (float, int)
                and isfinite(start) and isfinite(end) and 0 <= start < end)
    except OverflowError:
        return False


def valid_turn(turn):
    if not isinstance(turn, dict) or not valid_interval(turn.get("start"), turn.get("end")):
        return False
    label = turn.get("speaker")
    return isinstance(label, str) and bool(label) and label == label.strip() and label.upper() != "UNKNOWN"


def validate_protocol(collar, include_overlap):
    if type(collar) not in (int, float) or collar != 0 or include_overlap is not True:
        raise ValueError("DER supports only collar=0 and include_overlap=True")


def maximum_assignment(weights):
    """Minimum-cost augmenting paths on a square matrix padded with zero-weight dummies."""
    rows = len(weights)
    cols = len(weights[0]) if rows else 0
    size = max(rows, cols)
    # Index zero is a sentinel used to grow each augmenting path.
    row_potential = [0] * (size + 1)
    col_potential = [0] * (size + 1)
    row_at = [0] * (size + 1)
    previous = [0] * (size + 1)
    for row in range(1, size + 1):
        row_at[0] = row
        col = 0
        distance = [None] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[col] = True
            active_row = row_at[col]
            delta, next_col = None, 0
            for candidate in range(1, size + 1):
                if used[candidate]:
                    continue
                weight = weights[active_row - 1][candidate - 1] if active_row <= rows and candidate <= cols else 0
                reduced = -weight - row_potential[active_row] - col_potential[candidate]
                if distance[candidate] is None or reduced < distance[candidate]:
                    distance[candidate], previous[candidate] = reduced, col
                if delta is None or distance[candidate] < delta:
                    delta, next_col = distance[candidate], candidate
            for candidate in range(size + 1):
                if used[candidate]:
                    row_potential[row_at[candidate]] += delta
                    col_potential[candidate] -= delta
                elif distance[candidate] is not None:
                    distance[candidate] -= delta
            col = next_col
            if row_at[col] == 0:
                break
        while col:
            parent = previous[col]
            row_at[col] = row_at[parent]
            col = parent
    return sorted((row_at[col] - 1, col - 1) for col in range(1, cols + 1)
                  if 0 < row_at[col] <= rows and weights[row_at[col] - 1][col - 1] > 0)


def der(reference, hypothesis, uem, *, collar=0, include_overlap=True):
    """Score one recording. Times are interpreted from their decimal representations."""
    validate_protocol(collar, include_overlap)
    if (not isinstance(uem, (tuple, list)) or not uem
            or any(not isinstance(span, (tuple, list)) or len(span) != 2 or not valid_interval(*span)
                   for span in uem)):
        raise ValueError("UEM must contain valid intervals")
    if any(right[0] < left[1] for left, right in zip(uem, uem[1:])):
        raise ValueError("UEM must be sorted and nonoverlapping")

    events = defaultdict(Counter)
    region = (2, "")
    for begin, end in uem:
        events[Fraction(str(begin))][region] += 1
        events[Fraction(str(end))][region] -= 1
    for side, turns in enumerate((reference, hypothesis)):
        for turn in turns:
            if not valid_turn(turn):
                raise ValueError("Invalid diarization turn")
            key = side, turn["speaker"]
            events[Fraction(str(turn["start"]))][key] += 1
            events[Fraction(str(turn["end"]))][key] -= 1

    activity = Counter()
    seen = (set(), set())
    active = (set(), set())
    joint = Counter()
    miss = false_alarm = total = paired_capacity = Fraction(0)
    boundaries = sorted(events)
    for start, end in zip(boundaries, boundaries[1:]):
        for key, delta in events[start].items():
            activity[key] += delta
            side, speaker = key
            if side < 2:
                if activity[key] > 0:
                    active[side].add(speaker)
                else:
                    active[side].discard(speaker)
        if not activity[region]:
            continue
        dt = end - start
        r, h = map(len, active)
        total += r * dt
        paired_capacity += min(r, h) * dt
        miss += max(0, r - h) * dt
        false_alarm += max(0, h - r) * dt
        for side in range(2):
            seen[side].update(active[side])
        for speaker in active[0]:
            for cluster in active[1]:
                joint[speaker, cluster] += dt

    people, clusters = map(sorted, seen)
    weights = [[joint[p, c] for c in clusters] for p in people]
    assignment = maximum_assignment(weights)
    agreement = sum(weights[i][j] for i, j in assignment)
    confusion = paired_capacity - agreement
    numerator = miss + false_alarm + confusion
    return {"status": "EVALUATED" if total else "NOT_EVALUABLE",
            "reason": None if total else "ZERO_REFERENCE_SPEAKER_TIME",
            "value": float(numerator / total) if total else None,
            "MISS": float(miss), "FA": float(false_alarm), "CONF": float(confusion), "TOTAL": float(total),
            "numerator": float(numerator), "denominator": float(total),
            "uem": uem, "protocol": {"collar_seconds": collar, "include_overlap": include_overlap,
                                     "hypothesis": "regular", "mapping": "global_one_to_one_per_recording"},
            "mapping": [{"reference": people[i], "hypothesis": clusters[j],
                         "overlap_seconds": float(weights[i][j])} for i, j in assignment],
            "speaker_counts_in_uem": {"reference": len(people), "hypothesis": len(clusters)},
            "unmatched_reference": sorted(set(people) - {people[i] for i, _ in assignment}),
            "unmatched_hypothesis": sorted(set(clusters) - {clusters[j] for _, j in assignment})}
