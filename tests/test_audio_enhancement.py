from io import BytesIO
from pathlib import Path
import subprocess

import numpy as np
import pytest
import soundfile as sf

from src.audio_checkpoint import checksum
from src.audio_enhancement import RATE, Enhancement, diagnose, enhance, preview, probe_source
from src.audio_jobs import LeaseLost
from src.audio_processor import ffmpeg_path, prepare_audio
from src.child_environment import child_environment
from src.storage_space import SpaceError


def wav(folder, samples):
    source = folder / "Тест записи.wav"
    sf.write(source, samples, RATE, subtype="PCM_16")
    return source


@pytest.mark.parametrize("arguments", [
    {"noise": True}, {"noise": 6.0}, {"noise": 24}, {"noise": "6,volume=100"},
    {"normalize": 1}, {"highpass": "yes"},
])
def test_reject_untrusted_filter_values(arguments):
    with pytest.raises(ValueError):
        Enhancement(**arguments)


def test_disabled_and_unsafe_target(tmp_path):
    source = wav(tmp_path, np.zeros(400))
    target = tmp_path / "out.wav"
    assert enhance(source, target, Enhancement(), runner=pytest.fail) == source
    assert not target.exists()
    before = checksum(source)
    with pytest.raises(ValueError):
        enhance(source, source, Enhancement(6))
    assert checksum(source) == before


def test_noise_vs_signal(tmp_path):
    # Identical noise floor on a quiet interval and a known tone. Measure the tone
    # independently of the noise so a uniform gain reduction cannot pass.
    t = np.arange(4 * RATE) / RATE
    tone = 0.15 * np.sin(2 * np.pi * 440 * t)
    tone[:2 * RATE] = 0
    source = wav(tmp_path, tone + np.random.default_rng(42).normal(0, 0.004, len(t)))
    digest = checksum(source)
    original, _ = sf.read(source)
    noise = slice(RATE, 2 * RATE)
    levels = []
    for nr in (6, 12, 18):
        output = enhance(source, tmp_path / f"clean{nr}.wav", Enhancement(nr))
        samples, rate = sf.read(output)
        assert rate == RATE and samples.shape == original.shape
        levels.append(np.std(samples[noise]) / np.std(original[noise]))
        assert 0.95 < np.dot(samples, tone) / np.dot(original, tone) < 1.05
    assert 0 < levels[2] < levels[1] < levels[0] < 0.8
    repeated = enhance(source, tmp_path / "repeat.wav", Enhancement(12))
    assert checksum(repeated) == checksum(tmp_path / "clean12.wav")
    assert checksum(source) == digest


@pytest.mark.parametrize("options", [
    Enhancement(6), Enhancement(12), Enhancement(18),
    Enhancement(highpass=True), Enhancement(18, True, True),
])
def test_time_axis_and_edges(tmp_path, options):
    # 1 ms (16 samples) matches the display precision. Include both edges and use a
    # non-integral number of FFmpeg filter blocks to exercise the final flush.
    markers = np.array([0, 7501, 67507, 122491, 160012])
    samples = np.zeros(160013, dtype=np.int16)
    samples[markers] = 18000
    source = wav(tmp_path, samples)
    output = enhance(source, tmp_path / "out.wav", options)
    values, rate = sf.read(output, dtype="int16")
    assert len(values) == len(samples) and rate == RATE
    positions = np.flatnonzero(np.abs(values) > 8000)
    assert positions.shape == markers.shape
    assert np.max(np.abs(positions - markers)) <= RATE // 1000


def test_highpass_and_normalization(tmp_path):
    t = np.arange(RATE) / RATE
    hum = np.sin(2 * np.pi * 30 * t)
    useful = np.sin(2 * np.pi * 1000 * t)
    source = wav(tmp_path, 0.02 * (hum + useful))
    output = enhance(source, tmp_path / "out.wav", Enhancement(normalize=True, highpass=True))
    values, _ = sf.read(output)
    assert abs(values @ hum) < 0.25 * (values @ useful)
    assert 1.9 < (values @ useful) / (0.02 * (useful @ useful)) <= 2.01
    assert diagnose(output).peak <= 0.892


@pytest.mark.parametrize("frames, amplitude", [(100, 0.02), (RATE, 0.0), (RATE, 0.0001)])
def test_avoid_boost_on_short_or_quiet_inputs(tmp_path, frames, amplitude):
    source = wav(tmp_path, np.full(frames, amplitude))
    output = enhance(source, tmp_path / "out.wav", Enhancement(normalize=True))
    assert diagnose(output) == diagnose(source)


@pytest.mark.parametrize("options", [Enhancement(normalize=True), Enhancement(6, highpass=True)])
def test_clipping_and_limited_gain(tmp_path, options):
    samples = np.full(RATE, 0.02)
    samples[0] = -1
    samples[-1] = 1
    source = wav(tmp_path, samples)
    assert diagnose(source).clipping
    output = enhance(source, tmp_path / "out.wav", options)
    assert not diagnose(output).clipping
    assert diagnose(output).peak <= 0.892


def test_preview_only_selected_interval(tmp_path):
    source = wav(tmp_path, np.arange(3 * RATE, dtype=np.int16))
    original, cleaned = preview(source, Enhancement(12), start=1.5, seconds=2)
    a, _ = sf.read(BytesIO(original), dtype="int16")
    b, _ = sf.read(BytesIO(cleaned), dtype="int16")
    assert len(a) == len(b) == 24000
    assert np.array_equal(a, sf.read(source, dtype="int16")[0][24000:])
    assert preview(source, Enhancement(), start=1.5, seconds=2) == (original, b"")
    assert list(tmp_path.iterdir()) == [source]
    for start, seconds in [(3, 1), (-1, 2), (0, 31), (float("nan"), 1), (0, float("inf"))]:
        with pytest.raises(ValueError):
            preview(source, Enhancement(6), start=start, seconds=seconds)


def test_source_metadata_and_real_conversion(tmp_path):
    source = tmp_path / "raw.wav"
    sf.write(source, np.full((44100, 2), 0.01), 44100)
    info = probe_source(source)
    assert (info.channels, info.sample_rate, info.duration) == (2, 44100, 1)
    video = tmp_path / "source.mkv"
    subprocess.run([ffmpeg_path(), "-nostdin", "-loglevel", "error", "-i", str(source),
                    "-c:a", "flac", str(video)], check=True, timeout=15,
                   env=child_environment("ffmpeg"), stderr=subprocess.DEVNULL)
    info = probe_source(video)
    assert (info.channels, info.sample_rate) == (2, 44100)
    before = checksum(video)
    pcm, duration = prepare_audio(video, tmp_path, max_duration=2)
    output = enhance(pcm, tmp_path / "out.wav", Enhancement(6))
    assert diagnose(output).duration == duration == 1
    assert checksum(video) == before


def test_invalid_input_and_disk_limit(tmp_path, monkeypatch):
    source = wav(tmp_path, np.zeros(RATE + 1))
    target = tmp_path / "out.wav"
    with pytest.raises(ValueError):
        enhance(source, target, Enhancement(6), max_duration=1)
    monkeypatch.setattr("src.storage_space.shutil.disk_usage", lambda _: type("Disk", (), {"free": 1})())
    with pytest.raises(SpaceError):
        enhance(source, target, Enhancement(6))
    source.write_bytes(b"bad")
    with pytest.raises(ValueError):
        diagnose(source)
    assert not target.exists()


@pytest.mark.parametrize("failure", [LeaseLost, subprocess.TimeoutExpired, ValueError])
def test_abort_cleans_partial_output(tmp_path, monkeypatch, failure):
    source = wav(tmp_path, np.zeros(100))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-only")

    def fail(command, *, timeout, env):
        assert "DEEPSEEK_API_KEY" not in env
        assert command[command.index("-protocol_whitelist")+1] == "file,pipe"
        assert timeout <= 3600 and command[command.index("-af")+1].startswith("apad=")
        Path(command[-1]).write_bytes(b"partial")
        if failure is subprocess.TimeoutExpired:
            raise failure(command, timeout)
        if failure is LeaseLost:
            raise failure()
        return subprocess.CompletedProcess(command, 0)

    error = RuntimeError if failure is subprocess.TimeoutExpired else failure
    with pytest.raises(error):
        enhance(source, tmp_path / "out.wav", Enhancement(12), runner=fail)
    assert list(tmp_path.iterdir()) == [source]
