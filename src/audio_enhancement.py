"""Optional filters on private mono PCM. Model inputs and upload bytes remain separate."""
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from math import isfinite, sqrt
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np
import soundfile as sf

from src.access import private_path
from src.audio_checkpoint import checksum
from src.audio_processor import SUPPORTED, check_pcm_header, ffmpeg_path
from src.child_environment import child_environment
from src.storage_space import DEFAULT_RESERVE, Requirement, check_space

RATE = 16000
MAX_SECONDS = 14400
MAX_PREVIEW = 30
MAX_HEADER = 4096
PEAK_LIMIT = 0.891  # -1 dBFS
# At 16 kHz afftdn has a 25 ms lookahead. Flush the tail before removing the delay.
AFFTDN_DELAY = 400


@dataclass(frozen=True)
class Enhancement:
    noise: int = 0
    normalize: bool = False
    highpass: bool = False

    def __post_init__(self):
        if (type(self.noise) is not int or self.noise not in (0, 6, 12, 18)
                or type(self.normalize) is not bool or type(self.highpass) is not bool):
            raise ValueError("Неверные параметры обработки звука.")

    @property
    def enabled(self):
        return bool(self.noise or self.normalize or self.highpass)


@dataclass(frozen=True)
class SourceInfo:
    sample_rate: int
    channels: int
    duration: float | None


@dataclass(frozen=True)
class AudioInfo:
    frames: int
    peak: float
    rms: float
    clipping: bool
    sample_rate: int = RATE
    channels: int = 1

    @property
    def duration(self):
        return self.frames / RATE

    @property
    def quiet(self):
        return self.rms < 0.01  # -40 dBFS


@lru_cache(maxsize=4)
def _available_filters(executable, modified, size):
    result = subprocess.run([executable, "-nostdin", "-hide_banner", "-filters"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            env=child_environment("ffmpeg"), timeout=10, check=True)
    return {parts[1] for line in result.stdout.decode("ascii", "replace").splitlines()
            if len(parts := line.split()) >= 3 and parts[2] == "A->A"}


def filters_available(options):
    if not options.enabled:
        return True
    required = {"alimiter"}
    if options.noise:
        required.update(("afftdn", "apad", "atrim"))
    if options.highpass:
        required.add("highpass")
    if options.normalize:
        required.add("volume")
    try:
        executable = ffmpeg_path()
        info = Path(executable).stat()
        return required <= _available_filters(executable, info.st_mtime_ns, info.st_size)
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return False


def _ffmpeg():
    return [ffmpeg_path(), "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
            "-max_alloc", str(64 * 1024**2), "-threads", "1", "-filter_threads", "1",
            "-protocol_whitelist", "file,pipe"]


def probe_source(source: Path) -> SourceInfo:
    """Read local header information. For video use only the first decoded audio frame."""
    source = private_path(source)
    if source.suffix.lower() not in SUPPORTED or not source.is_file():
        raise ValueError("Недоступная запись.")
    try:
        with source.open("rb") as stream:
            info = sf.info(stream)
        if info.frames > 0 and info.samplerate > 0:
            return SourceInfo(info.samplerate, info.channels, info.duration)
    except (OSError, RuntimeError, ValueError):
        pass
    # A short WAV on stdout reports the original rate and channels without parsing
    # arbitrary media metadata, logging filenames or trusting a container duration.
    command = _ffmpeg() + [
        "-format_whitelist", "wav,mp3,mov,flac,matroska,webm", "-i", str(source),
        "-map", "0:a:0", "-vn", "-frames:a", "1", "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"]
    try:
        result = subprocess.run(command, env=child_environment("ffmpeg"), timeout=15,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if result.returncode == 0:
            info = sf.info(BytesIO(result.stdout))
            if info.channels > 0 and info.samplerate > 0:
                return SourceInfo(info.samplerate, info.channels, None)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
        pass
    raise ValueError("Не удалось определить параметры аудиодорожки.")


def _frames(source, max_duration):
    if type(max_duration) is not int or not 1 <= max_duration <= MAX_SECONDS:
        raise ValueError("Неверное ограничение длительности.")
    source = private_path(source)
    try:
        size = source.stat().st_size
        if size > max_duration * RATE * 2 + MAX_HEADER:
            raise ValueError
        info = sf.info(source)
        if (info.format != "WAV" or info.subtype != "PCM_16" or info.channels != 1
                or info.samplerate != RATE or not 0 < info.frames <= max_duration * RATE
                or not 44 <= size - 2 * info.frames <= MAX_HEADER):
            raise ValueError
        check_pcm_header(source, info.frames)
        return info.frames
    except (OSError, RuntimeError, ValueError):
        raise ValueError("Ожидается непустая дорожка WAV PCM 16 бит, моно, 16 кГц.") from None


def diagnose(source: Path, *, max_duration=3600) -> AudioInfo:
    """Measure without keeping an entire recording in memory."""
    frames = _frames(source, max_duration)
    count = 0
    square_sum = peak = 0.0
    clipping = False
    with sf.SoundFile(source) as stream:
        for block in stream.blocks(blocksize=65536, dtype="float64"):
            count += len(block)
            square_sum += float(np.sum(np.square(block)))
            peak = max(peak, float(np.max(np.abs(block))))
            clipping |= bool(np.any((block >= 32767 / 32768) | (block <= -1.0)))
    if count != frames or not isfinite(square_sum):
        raise ValueError("Повреждённая аудиодорожка.")
    return AudioInfo(frames, peak, sqrt(square_sum / frames), clipping)


def _filters(options, info):
    filters = []
    if options.highpass:
        filters.append("highpass=f=80")
    if options.noise:
        filters.extend((f"apad=pad_len={AFFTDN_DELAY}", f"afftdn=nr={options.noise}",
                        f"atrim=start_sample={AFFTDN_DELAY}"))
    if options.normalize:
        # Bounded RMS gain, not integrated LUFS. Avoid amplifying silence, near-silence
        # and sub-400 ms clips. Limit peaks even if the preceding filters overshoot.
        if info.duration >= 0.4 and info.rms >= 0.001 and info.peak > 0:
            gain = min(2.0, 0.1 / info.rms, PEAK_LIMIT / info.peak)
            filters.append(f"volume={gain:.9f}")
    # Even highpass alone can overshoot on a near-full-scale input.
    filters.append(f"alimiter=limit={PEAK_LIMIT}:level=0:latency=1")
    return ",".join(filters)


def enhance(source: Path, target: Path, options: Enhancement, *, runner=None,
            max_duration=3600, reserve=DEFAULT_RESERVE) -> Path:
    """Produce a separate WAV, returning the original path without decoding when disabled."""
    if type(options) is not Enhancement:
        raise ValueError("Неверные параметры обработки звука.")
    source = private_path(source)
    if not options.enabled:
        return source
    target = private_path(target)
    if target.suffix.lower() != ".wav" or target.exists():
        raise ValueError("Нужен новый файл WAV.")
    info = diagnose(source, max_duration=max_duration)
    budget = info.frames * 2 + MAX_HEADER
    check_space(Requirement(target.parent, reserve, budget))
    before = checksum(source)
    temporary = target.parent / f"audio_{uuid4().hex}.wav"
    command = _ffmpeg() + [
        "-n", "-format_whitelist", "wav", "-i", str(source), "-map", "0:a:0", "-vn",
        "-map_metadata", "-1", "-af", _filters(options, info), "-ar", str(RATE), "-ac", "1",
        "-c:a", "pcm_s16le", "-fs", str(budget), "-f", "wav", str(temporary)]
    try:
        kwargs = dict(env=child_environment("ffmpeg"), timeout=min(3600, 30 + info.duration * 2))
        if runner is None:
            result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs)
        else:
            result = runner(command, **kwargs)
        if result.returncode or _frames(temporary, max_duration) != info.frames:
            raise ValueError("Не удалось обработать звук с сохранением длительности.")
        if checksum(source) != before:
            raise ValueError("Исходная дорожка изменилась во время обработки.")
        # Reserve the destination exclusively. No existing version can be overwritten.
        with target.open("xb"):
            pass
        try:
            temporary.replace(target)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return target
    except subprocess.TimeoutExpired:
        raise RuntimeError("Превышено время обработки звука.") from None
    except OSError:
        raise RuntimeError("Не удалось записать обработанную дорожку.") from None
    finally:
        temporary.unlink(missing_ok=True)


def preview(source: Path, options: Enhancement, *, start=0, seconds=15,
            max_duration=3600) -> tuple[bytes, bytes]:
    """Two bounded WAV clips of the same interval. Never launch a model."""
    if type(options) is not Enhancement:
        raise ValueError("Неверные параметры обработки звука.")
    if (type(start) not in (float, int) or not 0 <= start < MAX_SECONDS
            or type(seconds) not in (float, int) or not 0 < seconds <= MAX_PREVIEW):
        raise ValueError("Неверный интервал прослушивания.")
    frames = _frames(source, max_duration)
    first = round(start * RATE)
    length = min(frames - first, round(seconds * RATE))
    if length <= 0:
        raise ValueError("За пределами записи.")
    with sf.SoundFile(source) as stream:
        stream.seek(first)
        samples = stream.read(length, dtype="int16")
    if len(samples) != length:
        raise ValueError("Повреждённая аудиодорожка.")
    clip = BytesIO()
    sf.write(clip, samples, RATE, format="WAV", subtype="PCM_16")
    if not options.enabled:
        return clip.getvalue(), b""
    check_space(Requirement(source.parent, DEFAULT_RESERVE, 2 * (length * 2 + MAX_HEADER)))
    original = source.parent / f"audio_{uuid4().hex}.wav"
    processed = source.parent / f"audio_{uuid4().hex}.wav"
    stream = original.open("xb")
    try:
        with stream:
            stream.write(clip.getvalue())
        enhance(original, processed, options, max_duration=MAX_PREVIEW)
        try:
            return clip.getvalue(), processed.read_bytes()
        finally:
            processed.unlink(missing_ok=True)
    finally:
        original.unlink(missing_ok=True)
