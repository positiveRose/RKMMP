"""Orchestration tests use stubs; these do NOT demonstrate ML accuracy."""
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import pytest
from config import Settings
from src.pipeline import run_stage


def test_auto_retries_cpu_after_native_crash(tmp_path):
    warnings, devices = [], []
    def execute(command, **kwargs):
        device = command[-1]
        devices.append(device)
        if device == 'cuda':
            return subprocess.CompletedProcess(command, -1073740791, b'', b'CUDA failure')
        Path(command[-2]).write_text(json.dumps({'device': 'cpu'}), encoding='utf-8')
        return subprocess.CompletedProcess(command, 0, b'', b'')
    with patch('src.pipeline.subprocess.run', side_effect=execute):
        result = run_stage('transcription', 'audio.wav', Settings(), tmp_path, warnings)
    assert result['device'] == 'cpu'
    assert devices == ['cuda', 'cpu']
    assert any('CPU' in w for w in warnings)


def test_explicit_cuda_does_not_hide_failure(tmp_path):
    with patch('src.pipeline.subprocess.run', return_value=subprocess.CompletedProcess([], 1, b'', b'failure')) as run:
        with pytest.raises(RuntimeError):
            run_stage('transcription', 'audio.wav', Settings(device='cuda'), tmp_path, [])
        assert run.call_count == 1


def test_failure_does_not_expose_hf_token(tmp_path, monkeypatch):
    monkeypatch.setenv('HF_TOKEN', 'secret-for-test')
    with patch('src.pipeline.subprocess.run', return_value=subprocess.CompletedProcess([], 1, b'', b'error secret-for-test')):
        with pytest.raises(RuntimeError) as error:
            run_stage('diarization', 'audio.wav', Settings(device='cpu'), tmp_path, [])
        assert 'secret-for-test' not in str(error.value)


def test_orchestration_exports_with_mocked_models(tmp_path, monkeypatch):
    import wave
    import src.pipeline as pipeline
    wav = tmp_path / 'dialogue.wav'
    with wave.open(str(wav), 'wb') as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b'\x00' * 16000 * 6 * 2)
    monkeypatch.setattr(pipeline, 'OUTPUTS', tmp_path / 'outputs')
    def stage(name, *args):
        if name == 'diarization':
            turns = [{'start': a, 'end': b, 'speaker': s} for a, b, s in [(0, 2, 'x'), (2, 4, 'y'), (4, 6, 'x')]]
            return {'regular': turns, 'exclusive': turns, 'device': 'cpu'}
        return {'segments': [{'start': a, 'end': b, 'text': t, 'words': []} for a, b, t in
            [(0, 2, 'Привет.'), (2, 4, 'Здравствуйте.'), (4, 6, 'Обсудим проект.')]],
            'language': 'ru', 'device': 'cpu', 'compute_type': 'int8'}
    monkeypatch.setattr(pipeline, 'run_stage', stage)
    progress = []
    dialogue, paths = pipeline.process_recording(wav, Settings(device='cpu'), lambda p, msg: progress.append(p))
    assert [s.speaker for s in dialogue.segments] == ['SPEAKER_00', 'SPEAKER_01', 'SPEAKER_00']
    assert all(p.is_file() for p in paths.values())
    assert progress == sorted(progress) and progress[-1] == 100


@pytest.mark.parametrize('fail_asr', [False, True])
def test_completed_stage_evidence_survives_cleanup(tmp_path, monkeypatch, fail_asr):
    import src.pipeline as pipeline
    monkeypatch.setattr(pipeline, 'OUTPUTS', tmp_path / 'outputs')
    monkeypatch.setattr(pipeline, 'prepare_audio', lambda source, work: (work / 'prepared.wav', 1))
    def execute(command, **kwargs):
        stage = command[3]
        if stage == 'transcription' and fail_asr:
            return subprocess.CompletedProcess(command, 1, b'', b'decoder failed')
        result = ({'regular': [{'start': 0, 'end': 1, 'speaker': 'a'}], 'exclusive': [], 'device': 'cpu'}
                  if stage == 'diarization' else {'segments': [], 'raw_segments': [{'text': 'Ага'}],
                    'unaligned_segments': [{'text': 'Ага', 'start': None, 'end': None, 'code': 'segment_time_invalid'}],
                    'diagnostics': [{'code': 'segment_time_invalid'}],
                    'language': 'ru', 'device': 'cpu', 'compute_type': 'int8'})
        Path(command[-2]).write_text(json.dumps(result), encoding='utf-8')
        return subprocess.CompletedProcess(command, 0, b'', b'')
    with patch('src.pipeline.subprocess.run', side_effect=execute):
        if fail_asr:
            with pytest.raises(RuntimeError):
                pipeline.process_recording(tmp_path / 'source.wav', Settings(device='cpu'))
        else:
            dialogue, paths = pipeline.process_recording(tmp_path / 'source.wav', Settings(device='cpu'))
            assert dialogue.metadata['unaligned_asr'][0]['text'] == 'Ага'
            assert dialogue.metadata['possible_speech_without_asr']
            assert dialogue.metadata['warnings']
            assert 'Ага' in paths['txt'].read_text(encoding='utf-8')
    archive, = (tmp_path / 'outputs').glob('processing_*')
    assert (archive / 'diarization_cpu.json').is_file()
    assert (archive / 'settings.json').is_file()
    assert (archive / 'source.json').is_file()
    assert (archive / ('transcription_cpu_error.txt' if fail_asr else 'transcription_cpu.json')).is_file()


def test_timeout_does_not_accept_partial_result(tmp_path):
    def execute(command, **kwargs):
        Path(command[-2]).write_text('{"segments": []}', encoding='utf-8')
        raise subprocess.TimeoutExpired(command, 14400)
    with patch('src.pipeline.subprocess.run', side_effect=execute):
        with pytest.raises(RuntimeError, match='4'):
            run_stage('transcription', 'audio.wav', Settings(device='cpu'), tmp_path, [])
    assert (tmp_path / 'transcription_cpu_error.txt').is_file()


def test_expired_deadline_does_not_start_cpu(tmp_path):
    calls = []

    def expired(command, **kwargs):
        calls.append(command[-1])
        raise TimeoutError()

    with pytest.raises(TimeoutError):
        run_stage("transcription", "audio.wav", Settings(device="auto"), tmp_path, [], runner=expired)
    assert calls == ["cuda"]

def test_resume_rebuilds_stale_alignment_without_repeating_models(tmp_path):
    import src.pipeline as pipeline

    class SavedStages:
        reused = []
        gpu_lock = None
        run = None

        def pcm(self, function):
            return tmp_path / "prepared.wav", 2

        def stage(self, name, function, *, validate):
            old = {
                "diarization": {"regular": [dict(start=0, end=2.1, speaker="a")],
                                "exclusive": [], "device": "cpu"},
                "transcription": {"segments": [dict(start=0, end=2, text="Проверка", words=[])],
                                  "language": "ru", "device": "cpu", "compute_type": "int8"},
                "alignment": {"metadata": {}},
            }[name]
            if validate(old):
                self.reused.append(name)
                return old
            return function()

        def export(self, function):
            return function()

    execution = SavedStages()
    dialogue, paths = pipeline.process_recording(tmp_path / "source.wav", Settings(device="cpu"),
                                                 output_dir=tmp_path / "out", execution=execution)
    assert execution.reused == ["diarization", "transcription"]
    assert dialogue.diarization[0].end == 2
    assert dialogue.metadata["alignment_revision"] == pipeline.ALIGNMENT_REVISION
    assert json.loads(paths["json"].read_bytes())["diarization"][0]["end"] == 2
