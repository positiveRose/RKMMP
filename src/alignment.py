"""Conservative time-overlap alignment. Never invent a speaker in a gap."""
from dataclasses import asdict
from src.models import AlignedSegment, TranscriptSegment, Turn, word_text_parts


def overlap(a, b):
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def bounded_speakers(diarization, duration, diagnostics):
    """Keep raw hypotheses intact; clip only the intervals used in the dialogue."""
    def bounded(name):
        turns = []
        for raw in diarization[name]:
            turn = Turn(**raw)
            if turn.end > duration:
                code = "turn_time_invalid" if turn.start >= duration else "turn_time_clipped"
                diagnostics.append({"code": code, "start": turn.start, "end": turn.end, "track": name})
                if turn.start >= duration:
                    continue
                turn.end = duration
            turns.append(turn)
        return turns

    return normalize_speakers(bounded("regular"), bounded("exclusive"))


def normalize_speakers(regular: list[Turn], exclusive: list[Turn]):
    mapping = {}
    for turn in sorted(regular + exclusive, key=lambda t: (t.start, t.end, t.speaker)):
        if turn.speaker not in mapping:
            mapping[turn.speaker] = f'SPEAKER_{len(mapping):02d}'
    def convert(turns):
        return [Turn(t.start, t.end, mapping[t.speaker]) for t in sorted(turns, key=lambda t: t.start)]
    labels = {s: f'Говорящий {i + 1}' for i, s in enumerate(mapping.values())}
    return convert(regular), convert(exclusive), labels


def overlapping_intervals(turns: list[Turn]):
    events = {}
    for t in turns:
        events.setdefault(t.start, []).append((t.speaker, 1))
        events.setdefault(t.end, []).append((t.speaker, -1))
    active, result, previous = {}, [], None
    for time, changes in sorted(events.items()):
        speakers = sorted(k for k, count in active.items() if count > 0)
        if previous is not None and time > previous and len(speakers) > 1:
            if result and result[-1]['end'] == previous and result[-1]['speakers'] == speakers:
                result[-1]['end'] = time
            else:
                result.append({'start': previous, 'end': time, 'speakers': speakers})
        for speaker, change in changes:
            active[speaker] = active.get(speaker, 0) + change
        previous = time
    return result


def assign(item, turns, min_coverage, *, segment_tracks=None):
    # Union intervals per speaker, so duplicate tracks cannot inflate coverage.
    intervals = {}
    for t in turns:
        if overlap(item, t):
            intervals.setdefault(t.speaker, []).append((max(item.start, t.start), min(item.end, t.end)))
    scores = {}
    for speaker, spans in intervals.items():
        total, end = 0.0, -1.0
        for a, b in sorted(spans):
            total += max(0.0, b - max(a, end))
            end = max(end, b)
        scores[speaker] = total
    ranked = sorted(scores, key=lambda s: (-scores[s], s))
    if not ranked or scores[ranked[0]] / (item.end - item.start) < min_coverage:
        return None, True
    if len(ranked) > 1 and abs(scores[ranked[0]] - scores[ranked[1]]) < 1e-6:
        return None, True
    speaker = ranked[0]
    # A whole segment crossing a speaker boundary lacks word-level evidence.
    uncertain = segment_tracks is not None and any(
        t.speaker != speaker and overlap(item, t) for t in segment_tracks)
    return speaker, uncertain


def align(transcript: list[TranscriptSegment], regular: list[Turn], exclusive: list[Turn],
          merge_gap: float = 0.8, min_coverage: float = 0.5, diagnostics=None):
    turns = exclusive or regular
    overlaps = overlapping_intervals(regular)
    segment_tracks = regular + exclusive
    result = []
    previous_segment = None
    for segment in sorted(transcript, key=lambda s: s.start):
        parts = word_text_parts(segment)
        use_words = parts is not None
        if not use_words and segment.text.strip() and diagnostics is not None:
            diagnostics.append({'code': 'word_text_mismatch' if segment.words else 'segment_fallback',
                                'start': segment.start, 'end': segment.end, 'text': segment.text})
        for index, item in enumerate(segment.words if use_words else [segment]):
            if not item.text.strip():
                continue
            speaker, uncertain = assign(item, turns, min_coverage,
                                        segment_tracks=None if use_words else segment_tracks)
            overlapping = sorted({s for o in overlaps if o['start'] < item.end and o['end'] > item.start for s in o['speakers']})
            text = parts[index] if use_words else item.text.strip()
            word = asdict(item) if use_words else None
            if word is not None:
                word.update(speaker=speaker, uncertain=uncertain, overlapping_speakers=overlapping)
            if (result and result[-1].speaker == speaker and result[-1].uncertain == uncertain
                    and result[-1].overlapping_speakers == overlapping
                    and use_words and bool(result[-1].words)
                    and not any(t.speaker != speaker and t.start < item.start and t.end > result[-1].end
                                for t in regular)
                    and 0 <= item.start - result[-1].end <= merge_gap):
                old = result[-1]
                # Within a segment use exact original ASR separators, including hyphens/quotes.
                separator = '' if previous_segment is segment or text[:1].isspace() or text[:1] in '.,!?;:…' else ' '
                old.text += separator + text
                old.end = item.end
                if word is not None:
                    old.words.append(word)
            else:
                result.append(AlignedSegment(item.start, item.end, speaker, text.strip(),
                                             [word] if word is not None else [], overlapping, uncertain))
            previous_segment = segment
    return result
