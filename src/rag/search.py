"""Deterministic chunking, BM25, exact cosine search and rank fusion."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import isfinite, log1p
import json
import re
import unicodedata

from src.rag.documents import digest

TERMS = re.compile(r"[^\W_]+(?:[._:+#/-][^\W_]+)*(?:\+\+|#)?", re.UNICODE)
WORDS = re.compile(r"\S+")
SENTENCE = re.compile(r"[.!?…]+[»”\"')]*\s+")


def tokens(text):
    return TERMS.findall(unicodedata.normalize("NFKC", text).casefold())


@dataclass(frozen=True)
class ChunkConfig:
    mode: str = "C0"
    size: int = 64
    overlap: int = 12
    revision: str = "word-v1"

    def __post_init__(self):
        if self.mode not in ("C0", "C1") or not 0 <= self.overlap < self.size:
            raise ValueError("Некорректная конфигурация разбиения")


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    version: str
    name: str
    start: int
    end: int
    text: str
    blocks: tuple
    config: ChunkConfig


def split_document(doc, config, offsets=None):
    """Offsets are start/end of actual tokenizer units when supplied."""
    starts = []
    unit_spans = ([(match.start(), match.end()) for match in WORDS.finditer(doc.text)]
                  if offsets is None else offsets(doc.text))
    for start, end in unit_spans:
        if end > start and (not starts or start > starts[-1]):
            starts.append(start)
    if not doc.text:
        return []
    if starts:
        starts[0] = 0
    else:
        starts.append(0)
    starts.append(len(doc.text))
    boundaries = set()
    if config.mode == "C1":
        points = [b.start for b in doc.blocks] + [m.end() for m in SENTENCE.finditer(doc.text)]
        boundaries = {bisect_right(starts, pos) - 1 for pos in points}
    chunks = []
    # Blocks are emitted in text order by assemble, including empty rows.
    block_starts = [block.start for block in doc.blocks]
    block_ends = [block.end for block in doc.blocks]
    first = 0
    last = len(starts) - 1
    while first < last:
        stop = min(first + config.size, last)
        minimum = first + max(config.overlap + 1, (config.size + 1) // 2)
        if stop < last:
            stop = next((i for i in range(stop, minimum - 1, -1) if i in boundaries), stop)
        start, end = starts[first], starts[stop]
        signature = [doc.id, doc.version, config.mode, config.size, config.overlap,
                     config.revision, start, end]
        chunks.append(Chunk(digest(json.dumps(signature).encode()), doc.id, doc.version,
                            doc.source or doc.name, start, end, doc.text[start:end],
                            doc.blocks[bisect_right(block_ends, start):bisect_left(block_starts, end)],
                            config))
        if stop == last:
            break
        first = stop - config.overlap
    return chunks


@dataclass(frozen=True)
class SearchFilter:
    document_id: str | None = None
    version: str | None = None
    meeting: str | None = None
    speaker: str | None = None
    interval: tuple[float, float] | None = None

    def __post_init__(self):
        if self.speaker is not None and self.document_id is None:
            raise ValueError("A speaker filter requires a document ID")
        if self.interval is not None:
            start, end = self.interval
            if not (isfinite(start) and isfinite(end) and 0 <= start < end):
                raise ValueError("Expected finite time range 0 <= start < end")

    def indices(self, documents, chunks):
        sources = {(doc.id, doc.version): doc for doc in documents}
        for index, chunk in enumerate(chunks):
            doc = sources.get((chunk.document_id, chunk.version))
            if doc is None or (self.document_id is not None and doc.id != self.document_id):
                continue
            if self.version is not None and doc.version != self.version:
                continue
            if self.meeting is not None and doc.metadata.get("meeting_id", doc.source) != self.meeting:
                continue
            if self.speaker is not None or self.interval is not None:
                if not any(self.matches_block(block) for block in chunk.blocks):
                    continue
            yield index

    def scoped_chunks(self, chunks):
        """Keep original offsets, excluding unmatched speech from search and generation."""
        if self.speaker is None and self.interval is None:
            yield from chunks
            return
        seen = set()
        for chunk in chunks:
            for block in chunk.blocks:
                if not self.matches_block(block):
                    continue
                start = max(chunk.start, block.start)
                end = min(chunk.end, block.end)
                if start >= end:
                    continue
                # Overlapping windows can contain the same complete utterance.
                # Keep distinct slices of long utterances and distinct document versions.
                span = (chunk.document_id, chunk.version, block.id, start, end)
                if span in seen:
                    continue
                seen.add(span)
                identity = digest(json.dumps([chunk.id, block.id, start, end]).encode())
                yield replace(chunk, id=identity, start=start, end=end, blocks=(block,),
                              text=chunk.text[start - chunk.start:end - chunk.start])

    def matches_block(self, block):
        if self.speaker is not None and block.speaker != self.speaker:
            return False
        if self.interval is None:
            return True
        start, end = self.interval
        return (block.start_seconds is not None and block.end_seconds is not None
                and block.start_seconds < end and block.end_seconds > start)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class BM25:
    def __init__(self, chunks, k1=1.2, b=0.75):
        if not isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Некорректные k1/b")
        self.chunks = {item.id: item for item in chunks}
        self.postings = defaultdict(list)
        lengths = {}
        for chunk in self.chunks.values():
            counts = Counter(tokens(chunk.text))
            lengths[chunk.id] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term].append((chunk.id, count))
        average = sum(lengths.values()) / max(len(lengths), 1) or 1
        self.norms = {key: k1 * (1 - b + b * length / average) for key, length in lengths.items()}
        self.k1 = k1

    def search(self, query, k):
        scores = defaultdict(float)
        for term in dict.fromkeys(tokens(query)):
            postings = self.postings.get(term, ())
            frequency = len(postings)
            idf = log1p((len(self.chunks) - frequency + 0.5) / (frequency + 0.5))
            for key, count in postings:
                scores[key] += idf * count * (self.k1 + 1) / (count + self.norms[key])
        ranked = sorted(scores, key=lambda key: (-scores[key], key))
        return [Hit(self.chunks[key], scores[key]) for key in ranked[:max(k, 0)]]


def checked_vectors(values, rows, dimension):
    import numpy as np

    matrix = np.asarray(values, dtype=np.float32)
    if matrix.shape != (rows, dimension) or not np.isfinite(matrix).all():
        raise ValueError("Некорректная форма векторов или NaN/Inf")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4, rtol=0):
        raise ValueError("Векторы должны иметь единичную L2-норму")
    return matrix


class Dense:
    def __init__(self, chunks, provider, matrix):
        self.chunks = tuple(chunks)
        self.provider = provider
        self.matrix = checked_vectors(matrix, len(self.chunks), provider.dimension)

    def search(self, query, k):
        if not query.strip() or not self.chunks or k <= 0:
            return []
        query_vector = checked_vectors(self.provider.encode([query], "query"), 1,
                                       self.provider.dimension)[0]
        scores = self.matrix @ query_vector
        indices = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), self.chunks[i].id))
        return [Hit(self.chunks[i], float(scores[i])) for i in indices[:k]]


def rrf(rankings, k, constant=60):
    if constant <= 0:
        raise ValueError("Константа RRF должна быть положительной")
    scores = defaultdict(float)
    chunks = {}
    for branch in rankings:
        seen = set()
        for rank, hit in enumerate(branch, 1):
            key = hit.chunk.id
            if key not in seen:
                scores[key] += 1 / (constant + rank)
                chunks[key] = hit.chunk
                seen.add(key)
    ranked = sorted(scores, key=lambda key: (-scores[key], key))
    return [Hit(chunks[key], scores[key]) for key in ranked[:max(k, 0)]]


class Hybrid:
    def __init__(self, lexical, dense, depth=20):
        self.lexical = lexical
        self.dense = dense
        self.depth = depth

    def search(self, query, k):
        return rrf((self.lexical.search(query, self.depth),
                    self.dense.search(query, self.depth)), k)
