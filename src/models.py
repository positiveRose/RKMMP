from dataclasses import asdict, dataclass, field
import math


def invalid_word_order(previous, start, end):
    return (start < previous.start or end < previous.end
            or (start == previous.start and end == previous.end))


def word_text_parts(segment):
    """Recover exact separators from ASR text; None means words are incomplete."""
    if not segment.words:
        return None
    text, position, parts = segment.text.strip(), 0, []
    for index, word in enumerate(segment.words):
        if index and invalid_word_order(segment.words[index - 1], word.start, word.end):
            return None
        token = word.text.strip()
        begin = position
        while position < len(text) and text[position].isspace():
            position += 1
        if not token or not text.startswith(token, position):
            return None
        position += len(token)
        parts.append(text[begin:position])
    return parts if not text[position:].strip() else None


def validate_interval(start: float, end: float):
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise ValueError(f'Некорректный интервал: {start}–{end}')


@dataclass
class Turn:
    start: float
    end: float
    speaker: str

    def __post_init__(self):
        validate_interval(self.start, self.end)
        if not self.speaker:
            raise ValueError('Пустой ID говорящего.')


@dataclass
class Word:
    start: float
    end: float
    text: str
    probability: float | None = None

    def __post_init__(self):
        validate_interval(self.start, self.end)


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)

    def __post_init__(self):
        validate_interval(self.start, self.end)
        if any(w.start < self.start - 0.02 or w.end > self.end + 0.02 for w in self.words):
            raise ValueError('Слова выходят за границы сегмента.')


@dataclass
class AlignedSegment:
    start: float
    end: float
    speaker: str | None
    text: str
    words: list[dict] = field(default_factory=list)
    overlapping_speakers: list[str] = field(default_factory=list)
    uncertain: bool = False

    def __post_init__(self):
        validate_interval(self.start, self.end)
        if not self.text.strip():
            raise ValueError('Пустая реплика.')
        for word in self.words:
            Word(word['start'], word['end'], word['text'], word.get('probability'))
            if word['start'] < self.start or word['end'] > self.end:
                raise ValueError('Слово выходит за границы реплики.')


@dataclass
class Dialogue:
    source: str
    language: str
    duration: float
    processed_at: str
    speakers: dict[str, str]
    segments: list[AlignedSegment]
    diarization: list[Turn] = field(default_factory=list)
    exclusive_diarization: list[Turn] = field(default_factory=list)
    overlaps: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self):
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError('Длительность должна быть положительной.')
        for seg in self.segments:
            if seg.end > self.duration + 0.05:
                raise ValueError('Реплика выходит за длительность записи.')
            if seg.speaker is not None and seg.speaker not in self.speakers:
                raise ValueError('Неизвестный ID говорящего.')
            for item in [seg, *seg.words]:
                speaker = item.get('speaker') if isinstance(item, dict) else item.speaker
                overlaps = item.get('overlapping_speakers', []) if isinstance(item, dict) else item.overlapping_speakers
                if speaker is not None and speaker not in self.speakers:
                    raise ValueError('Неизвестный ID слова.')
                if any(s not in self.speakers for s in overlaps):
                    raise ValueError('Неизвестный ID перекрытия.')
        for turn in self.diarization + self.exclusive_diarization:
            if turn.speaker not in self.speakers:
                raise ValueError('Неизвестный акустический ID.')
        for item in self.overlaps:
            validate_interval(item['start'], item['end'])
            if any(s not in self.speakers for s in item['speakers']):
                raise ValueError('Неизвестный ID перекрытия.')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data['segments'] = [AlignedSegment(**s) for s in data['segments']]
        for key in ('diarization', 'exclusive_diarization'):
            data[key] = [Turn(**t) for t in data.get(key, [])]
        return cls(**data)
