# Mixture-consistency projection for separated stems.
#
# Usage: python -c <this file + "main()"> <mix> <vocals> <drums> <bass> <other>
#
# The Rust side appends the main() call, so the Stem Fission splitter can include
# this file as a library and reuse project() without running main().
#
# Demucs's stems don't sum back to the mix exactly (htdemucs_ft, a bag of four
# models, is noticeably worse at this than single-model htdemucs). This spreads
# the residual  R = X - sum(S_i)  back over the stems in STFT space, each bin
# weighted by that stem's share of the energy there, |S_i|^2 / sum_j |S_j|^2,
# so the leftover goes to whichever stem owns that time/frequency region. A
# final time-domain correction removes the tiny STFT round-trip error, so the
# stems sum to the mix to float precision.
#
# The mix is read through demucs.audio.AudioFile exactly the way
# demucs.separate read it (resampled to the model rate, stereo), so the
# reference is the very signal Demucs separated. Stems are rewritten in place
# as float32 WAV. Prints one JSON line with the sum->mix SDR before and after.

import json
import sys

import numpy as np
import soundfile as sf
import torch

# Prefixed because fission.py shares a namespace with this file and with the
# model, which has an N_FFT of its own.
PROJECT_N_FFT = 4096
PROJECT_HOP = PROJECT_N_FFT // 4
# Work in ~60 s chunks so memory stays flat on long tracks. The projection is
# local to each STFT bin, so processing a chunk with a margin of a few frames
# on each side and keeping only its center gives the same result as doing the
# whole track at once. Both are whole multiples of PROJECT_HOP so every chunk's frames
# land on the same grid as the whole track's; an off-grid chunk would project
# slightly different frames.
CHUNK = PROJECT_HOP * 2584  # ~60 s at 44.1 kHz
MARGIN = PROJECT_N_FFT * 2
EPS = 1e-10


def sdr(ref, est):
    noise = np.sum((ref - est) ** 2, dtype=np.float64)
    signal = np.sum(ref**2, dtype=np.float64)
    if noise == 0.0:
        return float("inf")
    return float(10.0 * np.log10(max(signal, EPS) / noise))


def project_chunk(x, stems, window):
    # x: (C, T), stems: (K, C, T) -> projected stems (K, C, T)
    length = x.shape[-1]

    def stft(sig):
        return torch.stft(sig, PROJECT_N_FFT, PROJECT_HOP, window=window, return_complex=True)

    spec = [stft(s) for s in stems]
    residual = stft(x) - sum(spec)
    power = [s.real**2 + s.imag**2 for s in spec]
    total = sum(power)
    silent = total < EPS
    out = []
    for s, p in zip(spec, power):
        w = torch.where(silent, torch.full_like(p, 1.0 / len(spec)), p / (total + EPS))
        out.append(torch.istft(s + w * residual, PROJECT_N_FFT, PROJECT_HOP, window=window, length=length))
    return torch.stack(out)


def project(mix, stems):
    """Project stems (K, C, T) onto mix (C, T); returns float32 (K, C, T)
    whose sum equals mix to float precision. Works for any K."""
    length = mix.shape[-1]
    window = torch.hann_window(PROJECT_N_FFT)
    x_all = torch.from_numpy(np.ascontiguousarray(mix, dtype=np.float32))
    s_all = torch.from_numpy(np.ascontiguousarray(stems, dtype=np.float32))
    out = np.empty(s_all.shape, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, length, CHUNK):
            end = min(start + CHUNK, length)
            lo, hi = max(0, start - MARGIN), min(length, end + MARGIN)
            proj = project_chunk(x_all[:, lo:hi], s_all[:, :, lo:hi], window)
            out[:, :, start:end] = proj[:, :, start - lo : end - lo].numpy()

    # Remove the STFT round-trip error so the sum is exact to float precision.
    out += (mix - out.sum(axis=0)) / out.shape[0]
    return out


def main():
    from demucs.audio import AudioFile

    mix_path, *stem_paths = sys.argv[1:]
    if len(stem_paths) != 4:
        sys.exit("expected <mix> <vocals> <drums> <bass> <other>")

    stems, rates = [], set()
    for path in stem_paths:
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        stems.append(data.T)
        rates.add(rate)
    if len(rates) != 1:
        sys.exit(f"stems have mismatched sample rates: {sorted(rates)}")
    rate = rates.pop()
    channels = stems[0].shape[0]

    mix = AudioFile(mix_path).read(streams=0, samplerate=rate, channels=channels).numpy()

    length = min(mix.shape[-1], *(s.shape[-1] for s in stems))
    mix = mix[:, :length].astype(np.float32)
    stems = np.stack([s[:, :length] for s in stems])

    before = sdr(mix, stems.sum(axis=0))

    out = project(mix, stems)

    after = sdr(mix, out.sum(axis=0))

    for path, data in zip(stem_paths, out):
        sf.write(path, data.T, rate, subtype="FLOAT")

    print(json.dumps({"sdr_before_db": before, "sdr_after_db": after}))

