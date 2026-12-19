"""Resume the interrupted independent-recording acceptance without rerunning auto.

Uses completed auto CUDA evidence, runs missing ASR once and forced2 once.
Original reports stay immutable; fresh reports record all reuse explicitly.
"""
from dataclasses import asdict
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from config import ROOT, Settings, OUTPUTS
from accept_sample import clean, inspect_dialogue, save, sha
from src.alignment import align, normalize_speakers, overlapping_intervals
from src.document_export import export_documents
from src.models import Dialogue, TranscriptSegment, Turn, Word
from src.diagnostics import result_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('interrupted_report', type=Path)
    args = parser.parse_args()
    old = json.loads(args.interrupted_report.read_text(encoding='utf-8'))
    source = Path(old['source'])
    if old['settings']['num_speakers'] is not None or sha(source) != old['preflight']['sha256']:
        raise ValueError('Expected unchanged source and auto settings.')
    auto_path = args.interrupted_report.parent / 'diarization_raw.json'
    auto = json.loads(auto_path.read_text(encoding='utf-8'))
    if old['stages']['diarization']['exit_code'] != 0 or auto['device'] != 'cuda':
        raise ValueError('Completed CUDA auto evidence is required.')
    audio = Path(old['preflight']['prepared_audio']['path'])
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex
    session = OUTPUTS / ('second_run_' + run_id)
    session.mkdir()
    stages = {}

    def worker(stage, settings):
        settings_path = session / f'{stage}_settings.json'
        save(settings_path, settings.to_dict())
        result = session / f'{stage}_raw.json'
        started = time.perf_counter()
        print(f'START {stage}', flush=True)
        done = subprocess.run([sys.executable, '-B', '-u', str(ROOT / 'accept_sample.py'),
                               '--worker', stage, str(audio), str(settings_path), str(result)],
                              cwd=ROOT, capture_output=True, timeout=14400)
        (session / f'{stage}.log').write_text(clean((done.stdout + done.stderr).decode('utf-8', errors='replace')), encoding='utf-8')
        stages[stage] = {'seconds': time.perf_counter() - started, 'exit_code': done.returncode}
        save(session / 'stages.json', stages)
        if done.returncode or not result.is_file():
            raise RuntimeError(f'{stage} failed; inspect {session / (stage + ".log")}')
        print(f'DONE {stage}', flush=True)
        return json.loads(result.read_text(encoding='utf-8'))

    settings = Settings(**old['settings'])
    transcription = worker('transcription', settings)
    # Complete/export auto before starting forced2 so a further interruption
    # cannot lose this completed mode.
    report_paths = []
    for mode in ('auto', 'forced2'):
        mode_settings = Settings(**dict(old['settings'], num_speakers=None if mode == 'auto' else 2))
        diar = auto if mode == 'auto' else worker('diarization', mode_settings)
        folder = session / mode
        folder.mkdir()
        regular, exclusive, speakers = normalize_speakers([Turn(**t) for t in diar['regular']], [Turn(**t) for t in diar['exclusive']])
        segments = [TranscriptSegment(s['start'], s['end'], s['text'], [Word(**w) for w in s['words']]) for s in transcription['segments']]
        diagnostics = list(transcription.get('diagnostics', []))
        aligned = align(segments, regular, exclusive, settings.merge_gap, settings.min_speaker_coverage, diagnostics)
        details = result_diagnostics(transcription, segments, regular, old['preflight']['duration_seconds'], diagnostics)
        dialogue = Dialogue(source.name, transcription['language'], old['preflight']['duration_seconds'],
                           datetime.now(timezone.utc).isoformat(), speakers,
                           aligned,
                           regular, exclusive, overlapping_intervals(regular),
                           {'settings': mode_settings.to_dict(), 'diarization_device': diar['device'],
                            'transcription_device': transcription['device'], 'compute_type': transcription['compute_type'],
                            **details, 'manual_edits': False, 'versions': old['versions']})
        paths = export_documents(dialogue, OUTPUTS)
        raw = {'diarization': diar, 'transcription': transcription}
        for name, value in raw.items():
            save(folder / f'{name}_raw.json', value)
        checks = inspect_dialogue(dialogue, paths, raw)
        stage_times = {'diarization': old['stages']['diarization'] if mode == 'auto' else stages['diarization'],
                       'transcription': stages['transcription']}
        report = dict(old, time_utc=datetime.now(timezone.utc).isoformat(), settings=mode_settings.to_dict(),
                      pipeline_completed=True, acceptance_passed=False, stages=stage_times, checks=checks,
                      metadata=dialogue.metadata, source_unchanged=sha(source) == old['preflight']['sha256'],
                      total_pipeline_seconds=None,
                      total_pipeline_seconds_note='Resumed stages; no uninterrupted end-to-end timing. See stages.',
                      stage_seconds_sum=sum(s['seconds'] for s in stage_times.values()),
                      provenance={'interrupted_auto_report': str(args.interrupted_report.resolve()),
                                  'reused_auto_diarization': str(auto_path.resolve()) if mode == 'auto' else None,
                                  'shared_transcription': str(session / 'transcription_raw.json'),
                                  'asr_runs_for_both_modes': 1},
                      status='Technical stages assembled with production alignment/export; listening required')
        save(folder / 'report.json', report)
        save(folder / 'manual_review.json', {'listened_to_original': False, 'actual_distinct_voices': None,
                                            'reference_transcript': None, 'missed_speech': None,
                                            'hallucinations': None,
                                            'segments': [dict(r, voice_correct=None, text_correct=None, timing_correct=None) for r in checks['segments']]})
        report_paths.append(str(folder / 'report.json'))
        print(f'REPORT {report_paths[-1]}', flush=True)
    done = subprocess.run([sys.executable, '-B', str(ROOT / 'summarize_acceptance.py'), *report_paths], cwd=ROOT)
    return done.returncode


if __name__ == '__main__':
    sys.exit(main())
