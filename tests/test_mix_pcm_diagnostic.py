import json
import sys
import wave

import numpy as np
import pytest

from mix_pcm_diagnostic import main, mix_pcm, read_pcm


def pcm(*samples):
    return np.array(samples, dtype="<i2")


def test_sum_offsets_ratios_and_one_quantization():
    a, b = pcm(4, -4, 3), pcm(2, 2, -2)
    result = mix_pcm(a, b, offsets=(2, 1), gains=(1, 2), common_gain=0.5, length=7)
    assert result.tolist() == [0, 2, 4, -4, 2, 0, 0]
    assert mix_pcm(a, b, offsets=(2, 1), gains=(0, 2), common_gain=0.5,
                   length=7).tolist() == [0, 2, 2, -2, 0, 0, 0]
    assert mix_pcm(pcm(1), pcm(1), offsets=(0, 0), gains=(0.5, 0.5), length=1).tolist() == [1]


@pytest.mark.parametrize("offsets,gains,length", [
    ((0, 0), (1, 1), 3), ((-1, 0), (1, 1), 3), ((2, 2), (1, 1), 2),
    ((0, 0), (float("nan"), 1), 3), ((0, 0), (-1, 1), 3)])
def test_overflow_or_bad_parameters(offsets, gains, length):
    with pytest.raises(ValueError):
        mix_pcm(pcm(32767), pcm(32767), offsets=offsets, gains=gains, length=length)


def test_cli_creates_wave_and_manifest(tmp_path, monkeypatch):
    a, b, output = tmp_path/"a.wav", tmp_path/"b.wav", tmp_path/"mix"
    for path in (a, b):
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(pcm(-4, 10).tobytes())
    monkeypatch.setattr(sys, "argv", ["mix", str(a), str(b), str(output), "--offsets", "0", "1",
                                      "--gains", "1", "0.5", "--length", "4"])
    main()
    result, rate = read_pcm(output/"mix.wav")
    manifest = json.loads((output/"manifest.json").read_text())
    assert result.tolist() == [-4, 8, 5, 0] and rate == 16000
    assert manifest["samples"] == 4 and manifest["offset_samples"] == [0, 1]
    assert len(manifest["wav_sha256"]) == 64 and len(manifest["sources"]) == 2
