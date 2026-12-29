# Stem Fission v1-Small separation.
#
# Run as  stem_fission.py + consistency.py + this file  on stdin:
#   python - <mix> <weights_dir> <out_dir> <auto|mps|cuda|cpu> <ffmpeg>
#
# The song is cut into 8 s chunks that overlap by half and are cross-faded back
# together, exactly like upstream's "medium" quality (its default for this
# model; "highest" doubles the time for a difference that barely measures).
# project() from consistency.py then makes the four stems sum to the mix.
#
# Writes float32 vocals/drums/bass/other.wav into <out_dir>. Progress goes to
# stderr as "PROGRESS <0..1> <message>" lines; the Rust side parses them.

import os
import subprocess
import sys

# These come from the files prepended to this one; the imports are repeated so
# it also reads on its own.
import numpy as np
import soundfile as sf
import torch

ENCODER_FILE = "stem-fission-v1-Small-encoder-da2aaa09.pt"
SEPARATOR_FILE = "stem-fission-v1-Small-separator-967e9642.pt"
# The order the separator returns its stems in.
STEMS = ("drums", "bass", "other", "vocals")

SONG_CHUNK = 8 * SAMPLE_RATE
SONG_HOP = SONG_CHUNK // 2
FADE = SONG_CHUNK // 10


def progress(fraction, message):
    print(f"PROGRESS {fraction:.4f} {message}", file=sys.stderr, flush=True)


def pick_device(requested):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_mix(path, ffmpeg):
    """Decode to 44.1 kHz stereo float32 [2, samples]."""
    channels = min(sf.info(path).channels, 2)
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-ac", str(channels)]
    # Keeps a surround downmix from summing past full scale.
    cmd += ["-rematrix_maxval", "1.0"]
    cmd += ["-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if run.returncode != 0:
        sys.exit("couldn't read the mix: " + run.stderr.decode("utf-8", "replace").strip())
    mix = np.frombuffer(run.stdout, dtype="<f4").reshape(-1, channels).T
    if mix.shape[1] == 0:
        sys.exit("the mix is empty")
    return np.ascontiguousarray(np.broadcast_to(mix, (CHANNELS, mix.shape[1])))


def load(model, path, device, dtype):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict({k: v.to(device, dtype) for k, v in state.items()}, assign=True)
    return model.eval().requires_grad_(False)


def load_models(weights_dir, device, dtype):
    with torch.device("meta"):
        encoder = AudioEncoder(EncoderConfig(dim=1024, depth=24))
        separator = Separator(
            SeparatorConfig(
                stems=4,
                dim=384,
                heads=6,
                bands=128,
                spectral_dim=128,
                spectral_heads=4,
                feature_layers=25,
                strides=(1, 2, 4, 8, 8, 4, 2, 1),
                conv_kernel=9,
                value_gain=True,
            )
        )
    return (
        load(encoder, os.path.join(weights_dir, ENCODER_FILE), device, dtype),
        load(separator, os.path.join(weights_dir, SEPARATOR_FILE), device, dtype),
    )


def separate_chunk(encoder, separator, chunk):
    """[2, samples] -> [stems, 2, samples]"""
    samples = chunk.shape[-1]
    chunk = chunk[None]
    features = encoder(chunk)
    mode = "reflect" if samples > SONG_CHUNK // 2 else "constant"
    chunk = torch.nn.functional.pad(chunk, (0, SONG_CHUNK - samples), mode=mode)
    return separator(chunk, features)[0, ..., :samples].float().cpu()


def separate_song(encoder, separator, mix, device):
    samples = mix.shape[-1]
    # Reflect past both ends so the real start and end sit mid-chunk.
    padding = SONG_HOP if samples > 2 * SONG_HOP else 0
    x = torch.nn.functional.pad(torch.from_numpy(mix), (padding, padding), mode="reflect")
    end_of_song = x.shape[-1]

    total = torch.zeros(len(STEMS), *x.shape)
    weight = torch.zeros(end_of_song)
    # Chunks starting past the song would hold only padding.
    starts = range(0, padding + samples, SONG_HOP)
    for n, start in enumerate(starts):
        end = min(start + SONG_CHUNK, end_of_song)
        window = torch.ones(end - start)
        if start > 0:
            window[:FADE] = torch.linspace(0, 1, FADE)[: end - start]
        if end < end_of_song:
            window[-FADE:] = torch.linspace(1, 0, FADE)

        part = x[:, start:end].to(device)
        out = separate_chunk(encoder, separator, part)
        if not torch.isfinite(out).all() and next(separator.parameters()).dtype != torch.float32:
            # float16 overflowed: redo this chunk, and the rest, in float32.
            print("float16 overflow; continuing in float32", file=sys.stderr, flush=True)
            encoder.float()
            separator.float()
            out = separate_chunk(encoder, separator, part)
        if not torch.isfinite(out).all():
            sys.exit("Stem Fission produced non-finite samples")

        total[..., start:end] += window * out
        weight[start:end] += window
        progress(0.02 + 0.92 * (n + 1) / len(starts), "Separating stems")
    return (total / weight)[..., padding : padding + samples].numpy()


def fission_main():
    mix_path, weights_dir, out_dir, requested, ffmpeg = sys.argv[1:6]
    device = pick_device(requested)
    # On Metal, float16 lands ~60 dB below the float32 result and runs a
    # quarter faster in half the memory.
    dtype = torch.float32 if device == "cpu" else torch.float16

    progress(0.0, "Loading Stem Fission")
    mix = read_mix(mix_path, ffmpeg)
    with torch.inference_mode():
        encoder, separator = load_models(weights_dir, device, dtype)
        progress(0.02, "Separating stems")
        stems = separate_song(encoder, separator, mix, device)
    del encoder, separator

    progress(0.94, "Matching stems to the mix")
    before = sdr(mix, stems.sum(axis=0))
    stems = project(mix, stems)
    for name, data in zip(STEMS, stems):
        sf.write(os.path.join(out_dir, f"{name}.wav"), data.T, SAMPLE_RATE, subtype="FLOAT")

    progress(1.0, "Separation done")
    after = sdr(mix, stems.sum(axis=0))
    print(f"REPORT device={device} sum_to_mix_db={before:.1f}->{after:.1f}", file=sys.stderr, flush=True)


fission_main()
