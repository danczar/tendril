# "Hybrid HQ" separation: BS-RoFormer vocals + htdemucs_ft instrumental stems.
#
# Run as  bs_roformer.py + consistency.py + this file  on stdin:
#   python - <mix> <checkpoint> <out_dir> <auto|mps|cuda|cpu>
#
# 1. BS-RoFormer (viperx ep_317) pulls the vocals out of the mix, and the
#    instrumental is the exact complement: mix - vocals.
# 2. htdemucs_ft's drums, bass and other specialists separate that
#    instrumental. Its fourth, vocal specialist is skipped: the vocals are
#    already done, which saves a quarter of the Demucs work.
# 3. Mixture consistency (project() from consistency.py) makes
#    drums + bass + other sum to the instrumental exactly, so all four stems
#    sum to the mix.
#
# Writes float32 vocals/drums/bass/other.wav into <out_dir>. Progress goes to
# stderr as "PROGRESS <0..1> <message>" lines; the Rust side parses them.

import gc
import sys

# These come from bs_roformer.py and consistency.py, which are prepended to
# this file; the imports are repeated so the file also reads on its own.
import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.audio import AudioFile
from demucs.pretrained import get_model

RATE = 44_100

# viperx BS-RoFormer ep_317 (SDR 12.98), from its published config.
ROFORMER_CONFIG = dict(
    dim=512,
    depth=12,
    stereo=True,
    num_stems=1,
    time_transformer_depth=1,
    freq_transformer_depth=1,
    freqs_per_bands=(2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129),
    dim_head=64,
    heads=8,
    stft_n_fft=2048,
    stft_hop_length=441,
    stft_win_length=2048,
    mask_estimator_depth=2,
)
ROFORMER_CHUNK = 352_800  # 8 s, the length it was trained on
# Chunks overlap by half. The reference config's 4x overlap costs twice as
# much for a 36 dB-below-signal difference, measured on Apple Silicon: 47 s vs
# 118 s per minute of audio together with float16 below.
ROFORMER_OVERLAP = 2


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


def free(device):
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def roformer_vocals(model, mix, device, lo, hi):
    """Overlap-add BS-RoFormer over 8 s chunks with faded edges, the same
    windowing as ZFTurbo's demix, so the seams between chunks don't show."""
    C = ROFORMER_CHUNK
    step = C // ROFORMER_OVERLAP
    fade = C // 10
    border = C - step

    channels, length = mix.shape
    x = torch.from_numpy(mix)
    padded = length > 2 * border
    if padded:
        # Reflect-pad so the real start and end sit mid-chunk, not at an edge.
        x = torch.nn.functional.pad(x[None], (border, border), mode="reflect")[0]
    total = x.shape[-1]

    base = torch.ones(C)
    base[:fade] = torch.linspace(0, 1, fade)
    base[-fade:] = torch.linspace(1, 0, fade)

    result = torch.zeros(channels, total)
    counter = torch.zeros(channels, total)
    starts = list(range(0, total, step))
    for n, i in enumerate(starts):
        part = x[:, i : i + C]
        size = part.shape[-1]
        if size < C:
            mode = "reflect" if size > C // 2 + 1 else "constant"
            part = torch.nn.functional.pad(part[None], (0, C - size), mode=mode)[0]
        window = base.clone()
        if i == 0:
            window[:fade] = 1
        if i + C >= total:
            window[-fade:] = 1
        out = model(part[None].to(device))[0, 0].float().cpu()
        result[:, i : i + size] += out[:, :size] * window[:size]
        counter[:, i : i + size] += window[:size]
        progress(lo + (hi - lo) * (n + 1) / len(starts), "Separating vocals (BS-RoFormer)")

    vocals = result / counter.clamp_min(1e-8)
    if padded:
        vocals = vocals[:, border:-border]
    return vocals.numpy()


def demucs_stems(instrumental, device, lo, hi):
    """Run htdemucs_ft's drums, bass and other specialists on the instrumental."""
    bag = get_model("htdemucs_ft")
    wanted = ["drums", "bass", "other"]
    plan = []
    for model, weights in zip(bag.models, bag.weights):
        picks = [s for s, w in zip(bag.sources, weights) if w and s in wanted]
        if picks:  # skips the vocal specialist, whose only weight is vocals
            plan.append((model, picks[0]))
    if sorted(s for _, s in plan) != sorted(wanted):
        sys.exit(f"unexpected htdemucs_ft layout: {bag.weights}")

    wav = torch.from_numpy(instrumental)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std()
    norm = (wav - mean) / (std + 1e-8)
    length = wav.shape[-1]

    stems = {}
    for k, (model, source) in enumerate(plan):
        a = lo + (hi - lo) * k / len(plan)
        b = lo + (hi - lo) * (k + 1) / len(plan)
        label = f"Separating {source} (Demucs {k + 1}/{len(plan)})"
        progress(a, label)

        def report(d, a=a, b=b, label=label):
            if d.get("state") == "end":
                done = min(1.0, (d.get("segment_offset", 0) + 1) / length)
                progress(a + (b - a) * done, label)

        with torch.no_grad():
            out = apply_model(
                model, norm[None], device=device, shifts=1, split=True,
                overlap=0.25, progress=False, callback=report,
            )[0]
        stems[source] = (out[model.sources.index(source)] * std + mean).numpy()
        progress(b, label)
        free(device)
    return [stems[s] for s in wanted]


def hybrid_main():
    mix_path, ckpt_path, out_dir, requested = sys.argv[1:5]
    device = pick_device(requested)
    torch.set_grad_enabled(False)

    progress(0.0, "Loading BS-RoFormer")
    mix = AudioFile(mix_path).read(streams=0, samplerate=RATE, channels=2).numpy().astype(np.float32)

    model = BSRoformer(**ROFORMER_CONFIG)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state), strict=True)
    model.to(device).eval()
    del state

    # float16 on GPUs: ~15% faster on Metal, 57 dB below the float32 result,
    # no NaNs in testing. The STFTs inside stay float32 (autocast skips them).
    if device in ("mps", "cuda"):
        with torch.autocast(device, dtype=torch.float16):
            vocals = roformer_vocals(model, mix, device, 0.0, 0.45)
    else:
        vocals = roformer_vocals(model, mix, device, 0.0, 0.45)
    if not np.isfinite(vocals).all():
        sys.exit("BS-RoFormer produced non-finite samples")
    instrumental = mix - vocals
    del model
    free(device)

    drums, bass, other = demucs_stems(instrumental, device, 0.45, 0.92)

    progress(0.92, "Matching stems to the mix")
    out = project(instrumental, np.stack([drums, bass, other]))

    names = ["vocals", "drums", "bass", "other"]
    for name, data in zip(names, [vocals, *out]):
        sf.write(f"{out_dir}/{name}.wav", data.T, RATE, subtype="FLOAT")

    total = vocals + out.sum(axis=0)
    progress(1.0, "Separation done")
    print(f"REPORT sum_to_mix_db={sdr(mix, total):.1f}", file=sys.stderr, flush=True)


hybrid_main()
