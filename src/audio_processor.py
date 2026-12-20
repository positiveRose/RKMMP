from pathlib import Path
import os
import shutil
import subprocess
import uuid

SUPPORTED = {'.wav', '.mp3', '.m4a', '.flac', '.mp4', '.mkv'}


def ffmpeg_path():
    custom = os.getenv('FFMPEG_PATH')
    if custom:
        from config import project_path

        custom = str(project_path(custom))
        if not Path(custom).is_file():
            raise RuntimeError('FFMPEG_PATH указывает на отсутствующий файл.')
        return custom
    found = shutil.which('ffmpeg')
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError('FFmpeg не найден. Установите imageio-ffmpeg или задайте FFMPEG_PATH.') from exc


def prepare_audio(source: Path, directory: Path):
    import soundfile as sf
    source = Path(source).resolve()
    if source.suffix.lower() not in SUPPORTED:
        raise ValueError('Поддерживаются WAV, MP3, M4A, FLAC, MP4 и MKV.')
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError('Файл отсутствует или пуст.')
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'audio_{uuid.uuid4().hex}.wav'
    command = [ffmpeg_path(), '-nostdin', '-hide_banner', '-loglevel', 'error', '-n', '-i', str(source),
               '-map', '0:a:0', '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(target)]
    try:
        done = subprocess.run(command, capture_output=True, timeout=3600, check=False)
    except subprocess.TimeoutExpired as exc:
        target.unlink(missing_ok=True)
        raise RuntimeError('Превышено время преобразования FFmpeg (1 час).') from exc
    if done.returncode:
        target.unlink(missing_ok=True)
        raise RuntimeError('FFmpeg не смог прочитать аудиодорожку.')
    try:
        info = sf.info(target)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    if info.frames == 0 or info.samplerate != 16000 or info.channels != 1:
        target.unlink(missing_ok=True)
        raise ValueError('Некорректная или пустая аудиодорожка.')
    return target, info.duration
