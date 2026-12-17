# BS-RoFormer, inference only, vendored for Tendril's "Hybrid HQ" model.
#
# Adapted from ZFTurbo/Music-Source-Separation-Training
# (models/bs_roformer/bs_roformer.py, attend.py; MIT, (c) 2024 Roman
# Solovyev) and lucidrains/rotary-embedding-torch (MIT, (c) 2021 Phil Wang).
# Trimmed to what the viperx ep_317 vocal checkpoint uses: no training loss,
# linear attention, PoPE, gradient checkpointing or beartype. Module and
# parameter names are unchanged so the checkpoint's state_dict loads with
# strict=True. Needs only torch and einops, both already in Tendril's env.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to
# deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
# sell copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions: The above copyright
# notice and this permission notice shall be included in all copies or
# substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
# WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

import torch
import torch.nn.functional as F
from einops import pack, rearrange, repeat, unpack
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
        # A Parameter (not a buffer) because that's how it's stored in the
        # checkpoint; it is never trained here.
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    def rotate_queries_or_keys(self, t):
        seq_len = t.shape[-2]
        pos = torch.arange(seq_len, device=t.device, dtype=self.freqs.dtype)
        freqs = torch.einsum("n, f -> n f", pos, self.freqs)
        freqs = repeat(freqs, "n f -> n (f r)", r=2)
        x = rearrange(t, "... (d r) -> ... d r", r=2)
        x1, x2 = x.unbind(dim=-1)
        rotated = rearrange(torch.stack((-x2, x1), dim=-1), "... d r -> ... (d r)")
        out = t.float() * freqs.cos() + rotated.float() * freqs.sin()
        return out.type(t.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, inner),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(inner, dim),
            nn.Dropout(0.0),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, rotary_embed):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.rotary_embed = rotary_embed
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        q = self.rotary_embed.rotate_queries_or_keys(q)
        k = self.rotary_embed.rotate_queries_or_keys(k)
        out = F.scaled_dot_product_attention(q, k, v)
        gates = self.to_gates(x)
        out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


class Transformer(nn.Module):
    def __init__(self, *, dim, depth, dim_head, heads, rotary_embed):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.ModuleList([Attention(dim, heads, dim_head, rotary_embed), FeedForward(dim)])
            for _ in range(depth)
        )
        self.norm = nn.Identity()

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(nn.Module):
    def __init__(self, dim, dim_inputs):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = nn.ModuleList(
            nn.Sequential(RMSNorm(d), nn.Linear(d, dim)) for d in dim_inputs
        )

    def forward(self, x):
        parts = x.split(self.dim_inputs, dim=-1)
        return torch.stack([f(p) for p, f in zip(parts, self.to_features)], dim=-2)


def mlp(dim_in, dim_out, dim_hidden, depth):
    dims = (dim_in, *((dim_hidden,) * (depth - 1)), dim_out)
    layers = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class MaskEstimator(nn.Module):
    def __init__(self, dim, dim_inputs, depth, mlp_expansion_factor=4):
        super().__init__()
        hidden = dim * mlp_expansion_factor
        self.to_freqs = nn.ModuleList(
            nn.Sequential(mlp(dim, d * 2, hidden, depth), nn.GLU(dim=-1)) for d in dim_inputs
        )

    def forward(self, x):
        return torch.cat([f(b) for b, f in zip(x.unbind(dim=-2), self.to_freqs)], dim=-1)


class BSRoformer(nn.Module):
    def __init__(
        self,
        dim,
        *,
        depth,
        freqs_per_bands,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        dim_head=64,
        heads=8,
        stft_n_fft=2048,
        stft_hop_length=441,
        stft_win_length=2048,
        mask_estimator_depth=2,
    ):
        super().__init__()
        self.audio_channels = 2 if stereo else 1
        time_rotary = RotaryEmbedding(dim_head)
        freq_rotary = RotaryEmbedding(dim_head)
        kw = dict(dim=dim, dim_head=dim_head, heads=heads)
        self.layers = nn.ModuleList(
            nn.ModuleList(
                [
                    Transformer(depth=time_transformer_depth, rotary_embed=time_rotary, **kw),
                    Transformer(depth=freq_transformer_depth, rotary_embed=freq_rotary, **kw),
                ]
            )
            for _ in range(depth)
        )
        self.final_norm = RMSNorm(dim)
        self.stft_kwargs = dict(
            n_fft=stft_n_fft, hop_length=stft_hop_length, win_length=stft_win_length, normalized=False
        )
        self.win_length = stft_win_length
        assert sum(freqs_per_bands) == stft_n_fft // 2 + 1
        with_complex = tuple(2 * f * self.audio_channels for f in freqs_per_bands)
        self.band_split = BandSplit(dim, with_complex)
        self.mask_estimators = nn.ModuleList(
            MaskEstimator(dim, with_complex, mask_estimator_depth) for _ in range(num_stems)
        )

    def _stft(self, audio, window):
        # Complex STFT isn't implemented on every MPS build of torch; fall
        # back to the CPU for just this op and move the result back.
        try:
            return torch.stft(audio, **self.stft_kwargs, window=window, return_complex=True)
        except (RuntimeError, NotImplementedError):
            spec = torch.stft(
                audio.cpu(), **self.stft_kwargs, window=window.cpu(), return_complex=True
            )
            return spec.to(audio.device)

    def _istft(self, spec, window, length):
        try:
            return torch.istft(spec, **self.stft_kwargs, window=window, length=length)
        except (RuntimeError, NotImplementedError):
            out = torch.istft(spec.cpu(), **self.stft_kwargs, window=window.cpu(), length=length)
            return out.to(spec.device)

    def forward(self, raw_audio):
        # raw_audio: (batch, channels, time) -> (batch, stems, channels, time)
        device = raw_audio.device
        raw_audio, packed = pack([raw_audio], "* t")
        window = torch.hann_window(self.win_length, device=device)

        stft = torch.view_as_real(self._stft(raw_audio, window))
        stft = unpack(stft, packed, "* f t c")[0]
        stft = rearrange(stft, "b s f t c -> b (f s) t c")
        x = self.band_split(rearrange(stft, "b f t c -> b t (f c)"))

        for time_tf, freq_tf in self.layers:
            x = rearrange(x, "b t f d -> b f t d")
            x, ps = pack([x], "* t d")
            x = unpack(time_tf(x), ps, "* t d")[0]
            x = rearrange(x, "b f t d -> b t f d")
            x, ps = pack([x], "* f d")
            x = unpack(freq_tf(x), ps, "* f d")[0]

        x = self.final_norm(x)
        mask = torch.stack([m(x) for m in self.mask_estimators], dim=1)
        mask = rearrange(mask, "b n t (f c) -> b n f t c", c=2)

        spec = torch.view_as_complex(rearrange(stft, "b f t c -> b 1 f t c").float().contiguous())
        spec = spec * torch.view_as_complex(mask.float().contiguous())
        spec = rearrange(spec, "b n (f s) t -> (b n s) f t", s=self.audio_channels)
        spec[:, 0] = 0.0  # zero the DC bin, as upstream does

        audio = self._istft(spec, window, raw_audio.shape[-1])
        return rearrange(
            audio, "(b n s) t -> b n s t", s=self.audio_channels, n=len(self.mask_estimators)
        )
