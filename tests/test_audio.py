import hashlib
from pathlib import Path
import subprocess
import wave
import pytest
import soundfile as sf
from src.audio_processor import prepare_audio, ffmpeg_path


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / 'исходник.wav'
    with wave.open(str(path), 'wb') as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(44100)
        writer.writeframes(b'\x00' * 44100 * 4)
    return path


@pytest.mark.parametrize('suffix,codec', [('.wav', 'pcm_s16le'), ('.mp3', 'libmp3lame'),
    ('.m4a', 'aac'), ('.flac', 'flac'), ('.mp4', 'aac'), ('.mkv', 'flac')])
def test_real_ffmpeg_containers(wav, tmp_path, suffix, codec):
    source = tmp_path / ('контейнер' + suffix)
    subprocess.run([ffmpeg_path(), '-nostdin', '-loglevel', 'error', '-n', '-i', str(wav),
                    '-c:a', codec, str(source)], check=True, capture_output=True)
    before = hashlib.sha256(source.read_bytes()).digest()
    target, duration = prepare_audio(source, tmp_path / 'converted')
    assert hashlib.sha256(source.read_bytes()).digest() == before
    assert .9 <= duration <= 1.2
    info = sf.info(target)
    assert (info.channels, info.samplerate, info.subtype) == (1, 16000, 'PCM_16')


@pytest.mark.parametrize('content', [b'', b'not audio'])
def test_invalid_file(tmp_path, content):
    source = tmp_path / 'bad.mp4'
    source.write_bytes(content)
    with pytest.raises((ValueError, RuntimeError)):
        prepare_audio(source, tmp_path / 'converted')


def test_video_without_audio(tmp_path):
    source = tmp_path / 'silent.mp4'
    subprocess.run([ffmpeg_path(), '-nostdin', '-loglevel', 'error', '-n', '-f', 'lavfi',
        '-i', 'color=black:s=32x32:d=1', '-an', str(source)], check=True, capture_output=True)
    with pytest.raises(RuntimeError, match='аудиодорожку'):
        prepare_audio(source, tmp_path / 'converted')


def test_unique_conversion(wav, tmp_path):
    a, _ = prepare_audio(wav, tmp_path / 'converted')
    b, _ = prepare_audio(wav, tmp_path / 'converted')
    assert a != b


def test_standalone_ffmpeg_discards_unused_diagnostics(wav, tmp_path, monkeypatch):
    def simulate(command, **options):
        assert options.get("stdout") == options.get("stderr") == subprocess.DEVNULL
        assert not options.get("capture_output")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr("src.audio_processor.subprocess.run", simulate)
    with pytest.raises(RuntimeError):
        prepare_audio(wav, tmp_path / "converted")
