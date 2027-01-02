"""Text and provenance use half-open Unicode character offsets."""
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import json
import re
from zipfile import BadZipFile, ZipFile

from src.models import Dialogue, validate_interval

MAX_FILE = 8 * 1024**2
MAX_EXPANDED = 24 * 1024**2
MAX_BLOCKS = 100_000


def digest(data):
    return sha256(data).hexdigest()


@dataclass(frozen=True)
class Block:
    id: str
    start: int
    end: int
    speaker: str | None = None
    speaker_name: str | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    uncertain: bool | None = None
    overlapping_speakers: tuple[str, ...] = ()


@dataclass(frozen=True)
class Document:
    id: str
    name: str
    version: str
    file_hash: str
    text: str
    blocks: tuple[Block, ...]
    source: str | None = None
    aliases: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)

    @property
    def text_hash(self):
        return digest(self.text.encode())


def safe_name(name):
    leaf = PurePosixPath(name.replace("\\", "/")).name
    clean = re.sub(r"[\x00-\x1f\x7f]", "", leaf)
    if len(clean) <= 240:
        return clean or "document"
    suffix = PurePosixPath(clean).suffix
    if 0 < len(suffix) <= 16:
        return clean[:240 - len(suffix)] + suffix
    return clean[:240]


def assemble(name, raw, rows, document_id=None, source=None, metadata=None):
    """Rows hold exact text and the fields of Block other than offsets."""
    text_parts = []
    blocks = []
    position = 0
    for value, fields in rows:
        if len(blocks) >= MAX_BLOCKS or position + len(value) > MAX_EXPANDED:
            raise ValueError("Слишком много фрагментов или слишком большой текст")
        blocks.append(Block(start=position, end=position + len(value), **fields))
        text_parts.append(value)
        position += len(value) + 1
    file_hash = digest(raw)
    return Document(document_id or file_hash, safe_name(name), file_hash, file_hash,
                    "\n".join(text_parts), tuple(blocks), source, (), metadata or {})


def docx_text(raw):
    from docx import Document as WordDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    with ZipFile(BytesIO(raw)) as archive:
        members = archive.infolist()
        names = {m.filename for m in members}
        if (len(members) > 1024 or len(names) != len(members)
                or sum(m.file_size for m in members) > MAX_EXPANDED):
            raise ValueError("DOCX превышает допустимую структуру архива")
        for member in members:
            path = PurePosixPath(member.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in member.filename
                    or ":" in member.filename or member.flag_bits & 1):
                raise ValueError("Недопустимый элемент DOCX")
            content = archive.read(member)
            # The OOXML relationship may target XML without an .xml extension.
            if content.lstrip(b"\xef\xbb\xbf\xff\xfe\x00 \r\n\t").startswith(b"<"):
                xml = content.replace(b"\x00", b"").upper()
                if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
                    raise ValueError("DTD и сущности в DOCX запрещены")

    def blocks(container, depth=0):
        if depth > 16:
            raise ValueError("Слишком глубокая вложенность таблиц DOCX")
        for item in container.iter_inner_content():
            if isinstance(item, Paragraph):
                yield item.text
            elif isinstance(item, Table):
                seen = set()
                for row in item.rows:
                    for cell in row.cells:
                        if cell._tc not in seen:
                            seen.add(cell._tc)
                            yield from blocks(cell, depth + 1)

    result = []
    for value in blocks(WordDocument(BytesIO(raw))):
        if len(result) >= MAX_BLOCKS:
            raise ValueError("Слишком много фрагментов DOCX")
        result.append(value)
    return result


def _reject_constant(value):
    raise ValueError(f"Недопустимое число JSON: {value}")


def _dialogue(name, raw, document_id):
    data = json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_constant)
    if type(data) is not dict or data.get("schema_version", 1) != 1:
        raise ValueError("Ожидается Dialogue schema_version=1")
    dialogue = Dialogue.from_dict(data)
    if type(dialogue.source) is not str or type(dialogue.speakers) is not dict:
        raise ValueError("Некорректный источник или говорящие Dialogue")
    if any(type(name) is not str for name in dialogue.speakers.values()):
        raise ValueError("Имя говорящего должно быть строкой")
    rows = []
    for index, segment in enumerate(dialogue.segments):
        original = data["segments"][index]
        if "uncertain" in original and type(segment.uncertain) is not bool:
            raise ValueError("Некорректный uncertain в Dialogue")
        rows.append((segment.text, dict(
            id=f"segment:{index}", speaker=segment.speaker or "UNKNOWN",
            speaker_name=dialogue.speakers.get(segment.speaker)
            if segment.speaker not in (None, "UNKNOWN") else None,
            start_seconds=segment.start, end_seconds=segment.end,
            uncertain=original.get("uncertain"),
            overlapping_speakers=tuple(segment.overlapping_speakers))))
    for index, item in enumerate(dialogue.metadata.get("unaligned_asr", [])):
        fields = dict(id=f"unaligned:{index}", speaker="UNKNOWN")
        if (item.get("code") != "segment_time_invalid"
                and item.get("start") is not None and item.get("end") is not None):
            validate_interval(item["start"], item["end"])
            fields.update(start_seconds=item["start"], end_seconds=item["end"])
        rows.append((item["text"], fields))
    return assemble(name, raw, rows, document_id, safe_name(dialogue.source),
                    {"language": dialogue.language, "duration": dialogue.duration,
                     "processed_at": dialogue.processed_at, "speakers": dialogue.speakers,
                     "schema_version": dialogue.schema_version})


def load_document(name, raw, document_id=None):
    if len(raw) > MAX_FILE:
        raise ValueError("Файл больше 8 MiB")
    try:
        suffix = Path(safe_name(name)).suffix.lower()
        if suffix == ".json":
            document = _dialogue(name, raw, document_id)
        elif suffix in (".txt", ".docx"):
            if suffix == ".txt":
                if raw.count(b"\n") >= MAX_BLOCKS:
                    raise ValueError("Слишком много строк TXT")
                lines = raw.decode("utf-8-sig").split("\n")
            else:
                lines = docx_text(raw)
            document = assemble(name, raw, ((line, {"id": f"paragraph:{i}"})
                                            for i, line in enumerate(lines)), document_id)
        else:
            raise ValueError("Поддерживаются TXT, DOCX и Dialogue JSON")
        if not document.text.strip():
            raise ValueError("В документе нет текста")
        return document
    except (ValueError, KeyError, TypeError, AttributeError, BadZipFile,
            RecursionError, RuntimeError, OverflowError) as error:
        raise ValueError(f"{safe_name(name)}: {error}") from error
    except Exception as error:
        # python-docx and lxml expose several parser-specific exception types.
        if type(error).__module__.startswith(("docx.", "lxml.")):
            raise ValueError(f"{safe_name(name)}: повреждённый DOCX") from error
        raise


def read_document(path, document_id=None):
    path = Path(path)
    with path.open("rb") as stream:
        return load_document(path.name, stream.read(MAX_FILE + 1), document_id)
