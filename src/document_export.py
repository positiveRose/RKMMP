from datetime import datetime
from hashlib import file_digest
from pathlib import Path
import json
import os
import re
import uuid
from src.models import Dialogue


def timestamp(seconds):
    ms = round(seconds * 1000)
    hours, rest = divmod(ms, 3600000)
    minutes, rest = divmod(rest, 60000)
    sec, ms = divmod(rest, 1000)
    return f'{hours:02d}:{minutes:02d}:{sec:02d}.{ms:03d}'


def plain_text(dialogue):
    lines = [f'Расшифровка: {dialogue.source}', f'Дата обработки: {dialogue.processed_at}',
             f'Длительность: {timestamp(dialogue.duration)}', f'Число говорящих: {len(dialogue.speakers)}', '']
    for warning in dialogue.metadata.get('warnings', []):
        lines.extend([f'Предупреждение: {warning}', ''])
    for s in dialogue.segments:
        name = dialogue.speakers.get(s.speaker, 'Говорящий не определён')
        flags = (' [неуверенное назначение]' if s.uncertain else '') + (' [перекрытие речи]' if s.overlapping_speakers else '')
        lines.extend([f'[{timestamp(s.start)} – {timestamp(s.end)}] {name} ({s.speaker or "UNKNOWN"}){flags}:', s.text, ''])
    unaligned = dialogue.metadata.get('unaligned_asr', [])
    if not dialogue.segments and not unaligned:
        lines.append('Речь не распознана.')
    if unaligned:
        lines.extend(['Текст ASR без пригодных временных меток (говорящий не назначен):', ''])
        for item in unaligned:
            lines.extend([item['text'], ''])
    return '\n'.join(lines)


def docx_paragraphs(text):
    # XML disallows some control characters found in user edits and filenames.
    return [re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', line) for line in text.splitlines()]


def requires_manifest(folder_name):
    return bool(re.search(r"_v2-[a-f0-9]{32}$", folder_name))


def export_documents(dialogue: Dialogue, output_dir: Path, *, max_bytes=None, revision_id=None):
    from docx import Document
    # Revalidate edited data before writing.
    Dialogue.from_dict(dialogue.to_dict())
    output_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r'[^\w.-]+', '_', Path(dialogue.source).stem, flags=re.UNICODE)[:70].lstrip(".") or 'recording'
    manual = revision_id is not None
    if manual:
        if not re.fullmatch(r"[a-f0-9]{32}", revision_id):
            raise ValueError("Invalid revision identifier")
    else:
        revision_id = uuid.uuid4().hex
    # Keep the format marker outside the checksum file. Losing the manifest
    # must not silently downgrade an export to the legacy format.
    prefix = "v2-" if max_bytes is not None else ""
    folder = output_dir / f"{safe}_{datetime.now():%Y%m%d_%H%M%S}_{prefix}{revision_id}"

    text = plain_text(dialogue)
    staged = folder.with_name(f'.{folder.name}.pending')
    staged.mkdir(exist_ok=False)
    paths = {ext: staged / f'transcript.{ext}' for ext in ('docx', 'txt', 'json')}
    digest_path = staged / "transcript.docx.sha256"
    manifest = staged / "transcript.sha256.json"
    try:
        paths['txt'].write_text(text, encoding='utf-8')
        paths['json'].write_text(json.dumps(dialogue.to_dict(), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        document = Document()
        paragraphs = docx_paragraphs(text)
        document.add_heading(paragraphs[0], 0)
        for line in paragraphs[1:]:
            document.add_paragraph().add_run(line)
        document.save(paths['docx'])
        if max_bytes is not None and any(path.stat().st_size > max_bytes for path in paths.values()):
            raise ValueError("Export exceeds the web delivery limit")
        if manual:
            # A local retry can verify the exact exported bytes without parsing
            # a large archive as an imported knowledge-base document.
            with paths["docx"].open("rb") as stream:
                digest_path.write_text(file_digest(stream, "sha256").hexdigest(), encoding="ascii")
        if max_bytes is not None:
            digests = {}
            for ext, path in paths.items():
                with path.open("rb") as stream:
                    digests[ext] = file_digest(stream, "sha256").hexdigest()
            manifest.write_text(json.dumps(digests, sort_keys=True), encoding="ascii")
        if manual:
            # The editor clears the SQLite draft only after this export succeeds.
            from src.audio_jobs import sync_directory
            for path in staged.iterdir():
                with path.open("rb+") as stream:
                    os.fsync(stream.fileno())
            sync_directory(staged)
        staged.rename(folder)
    except BaseException:
        manifest.unlink(missing_ok=True)
        digest_path.unlink(missing_ok=True)
        for path in paths.values():
            path.unlink(missing_ok=True)
        staged.rmdir()
        raise
    if manual:
        sync_directory(output_dir)
    return {ext: folder / path.name for ext, path in paths.items()}
