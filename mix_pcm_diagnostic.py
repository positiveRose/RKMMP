"""Mix two mono PCM16 tracks without resampling or per-file normalization."""
import argparse
import json
from pathlib import Path
import wave

import numpy as np

from compare_asr_context import digest


def read_pcm(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getcomptype()) != (1, 2, "NONE"):
            raise ValueError(f"{path}: expected mono PCM16")
        count = stream.getnframes()
        data = np.frombuffer(stream.readframes(count), dtype="<i2")
        if data.size != count:
            raise ValueError(f"{path}: truncated PCM")
        return data, stream.getframerate()


def mix_pcm(first, second, *, offsets, gains, length, common_gain=1):
    """Float64 sum, one quantization to nearest PCM16, reject overflow."""
    if type(length) is not int or length <= 0:
        raise ValueError("Output length must be a positive sample count")
    if len(offsets) != 2 or len(gains) != 2:
        raise ValueError("Two offsets and gains are required")
    if not all(type(x) in (float, int) and np.isfinite(x) and x >= 0 for x in (*gains, common_gain)):
        raise ValueError("Gains must be finite and nonnegative")
    output = np.zeros(length, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        for signal, offset, gain in zip((first, second), offsets, gains, strict=True):
            if signal.ndim != 1 or signal.dtype != np.dtype("<i2"):
                raise ValueError("Expected one-dimensional PCM16 tracks")
            if type(offset) is not int or offset < 0 or offset + signal.size > length:
                raise ValueError("Track must fit at the requested sample offset")
            output[offset:offset+signal.size] += signal * (float(gain) * common_gain)
    rounded = np.rint(output)
    if not np.all(np.isfinite(rounded)) or np.any(rounded < -32768) or np.any(rounded > 32767):
        raise ValueError("PCM16 overflow. Reduce the common gain for every compared condition.")
    return rounded.astype("<i2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output_dir", type=Path, help="New folder for mix.wav and manifest.json")
    parser.add_argument("--offsets", type=int, nargs=2, required=True)
    parser.add_argument("--gains", type=float, nargs=2, default=[1, 1])
    parser.add_argument("--common-gain", type=float, default=1)
    parser.add_argument("--length", type=int, required=True)
    args = parser.parse_args()
    sources = (args.first, args.second)
    (a, rate), (b, other_rate) = map(read_pcm, sources)
    if rate != other_rate:
        raise ValueError("Sample rates must match")
    mixed = mix_pcm(a, b, offsets=args.offsets, gains=args.gains, length=args.length,
                    common_gain=args.common_gain)
    args.output_dir.mkdir(exist_ok=False)
    wav = args.output_dir / "mix.wav"
    with wav.open("xb") as handle, wave.open(handle, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(mixed.tobytes())
    manifest = {"rate": rate, "samples": args.length, "seconds": args.length / rate,
                "format": "mono PCM16 little endian", "offset_samples": args.offsets,
                "relative_second_offset_samples": args.offsets[1] - args.offsets[0],
                "gains": args.gains, "common_gain": args.common_gain,
                "sources": [{"path": str(path.resolve()), "sha256": digest(path), "samples": signal.size}
                            for path, signal in zip(sources, (a, b), strict=True)],
                "wav_sha256": digest(wav), "peak_pcm": int(np.max(np.abs(mixed.astype(np.int32)))),
                "quantization": "round-to-nearest ties-to-even once after summing; overflow rejected"}
    with (args.output_dir / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
