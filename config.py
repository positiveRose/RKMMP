"""Configuration for stage 1 only. No external audio processing services."""
from dataclasses import asdict, dataclass
from pathlib import Path
import os
import math

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
# Isolated children receive their configuration explicitly. Re-reading a shared
# dotenv here would silently restore credentials filtered by the parent.
settings_env = {} if os.getenv("RKMMP_CHILD_ROLE") else dotenv_values(ROOT / ".env")
for key, value in settings_env.items():
    if value:
        os.environ.setdefault(key, value)
os.environ['PYANNOTE_METRICS_ENABLED'] = '0'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
def project_path(value):
    """Resolve relative data paths from the project directory."""
    return ROOT / Path(value).expanduser()


AI_STORAGE = project_path(os.getenv("RKMMP_STORAGE") or "data")
INPUTS = project_path(os.getenv("RKMMP_INPUTS") or "inputs")
OUTPUTS = project_path(os.getenv("RKMMP_OUTPUTS") or "outputs")
os.environ.setdefault("HF_HOME", str(AI_STORAGE / "cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(AI_STORAGE / "cache" / "torch"))


@dataclass(frozen=True)
class Settings:
    model: str = 'small'
    language: str | None = 'ru'
    device: str = 'auto'
    num_speakers: int | None = None
    beam_size: int = 5
    vad_filter: bool = True
    condition_on_previous_text: bool = False
    no_speech_threshold: float = 0.6
    log_prob_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4
    merge_gap: float = 0.8
    min_speaker_coverage: float = 0.5
    diarization_model: str = 'pyannote/speaker-diarization-community-1'

    noise_reduction: int = 0
    normalize_volume: bool = False
    remove_hum: bool = False

    @property
    def enhanced(self):
        return bool(self.noise_reduction or self.normalize_volume or self.remove_hum)

    def __post_init__(self):
        if (type(self.noise_reduction) is not int or self.noise_reduction not in (0, 6, 12, 18)
                or type(self.normalize_volume) is not bool or type(self.remove_hum) is not bool):
            raise ValueError("Недопустимые параметры обработки звука.")
        if self.device not in {'auto', 'cpu', 'cuda'}:
            raise ValueError('Устройство: auto, cpu или cuda.')
        if self.num_speakers is not None and (type(self.num_speakers) is not int or self.num_speakers < 1):
            raise ValueError('Количество говорящих должно быть положительным целым числом.')
        if (type(self.beam_size) is not int or self.beam_size < 1
                or not 0 <= self.min_speaker_coverage <= 1
                or not math.isfinite(self.merge_gap) or self.merge_gap < 0):
            raise ValueError('Недопустимые параметры декодирования/согласования.')
        if self.diarization_model != 'pyannote/speaker-diarization-community-1' and not Path(self.diarization_model).is_dir():
            raise ValueError('Допустима Community-1 или локальная папка модели.')

    def to_dict(self):
        data = asdict(self)
        # Keep the original job identity and checkpoint format when processing is off.
        if not self.enhanced:
            for name in ("noise_reduction", "normalize_volume", "remove_hum"):
                del data[name]
        return data
