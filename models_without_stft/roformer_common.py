"""Shared Roformer network layers."""
from itertools import accumulate, pairwise

import torch
from torch import nn, einsum
from torch.nn import Module, ModuleList
import torch.nn.functional as F
from typing import Tuple
from einops import rearrange


def concat_in_groups(values, dim):
    # Many backends bind one buffer per input, so bound each concatenation.
    while len(values) > 8:
        values = [torch.cat(values[start:start + 8], dim=dim) for start in range(0, len(values), 8)]
    return torch.cat(values, dim=dim)


def stack_in_groups(values, dim):
    if len(values) <= 8:
        return torch.stack(values, dim=dim)
    return concat_in_groups([value.unsqueeze(dim) for value in values], dim=dim)


def slice_bands(x, bounds):
    torch._assert(x.shape[-1] == bounds[-1][1], 'Unexpected number of spectral features')
    return tuple(x[..., start:stop] for start, stop in bounds)


def rotary_tables(embed, length):
    positions = torch.arange(length, device=embed.freqs.device, dtype=embed.freqs.dtype)
    phase = (positions[:, None] / embed.interpolate_factor) * embed.freqs[None, :]
    phase = torch.stack((phase, phase), dim=-1).reshape(length, 2 * phase.shape[-1])
    return phase.cos(), phase.sin()


def prepare_rotary(embed, length):
    embed.export_rotary = True
    embed.cache_if_possible = False
    if length is not None:
        cos, sin = rotary_tables(embed, length)
        embed.register_buffer('export_cos', cos, persistent=False)
        embed.register_buffer('export_sin', sin, persistent=False)


def rotate(q, k, embed):
    if hasattr(embed, 'export_cos'):
        cos, sin = embed.export_cos, embed.export_sin
    else:
        cos, sin = rotary_tables(embed, q.shape[-2])
    def apply(x):
        a, b = x[..., ::2], x[..., 1::2]
        half = torch.stack((-b, a), dim=-1).flatten(-2)
        return x * cos + half * sin
    return apply(q), apply(k)


class Attend(nn.Module):
    def __init__(self, dropout=0.):
        super().__init__()
        self.attn_dropout = nn.Dropout(dropout)
        self.use_matmul = False
        self.num_bands = None

    def _matmul_attention(self, q, k, v, scale):
        sim = torch.matmul(q * scale, k.transpose(-1, -2))
        return torch.matmul(self.attn_dropout(sim.softmax(dim=-1)), v)

    def _time_attention(self, q, k, v, scale):
        # Separate batch and band axes. Each band still attends over all frames.
        q = q.unflatten(0, (-1, self.num_bands))
        k = k.unflatten(0, (-1, self.num_bands))
        v = v.unflatten(0, (-1, self.num_bands))
        groups = []
        for start in range(0, self.num_bands, 2):
            stop = min(start + 2, self.num_bands)
            context = self._matmul_attention(q[:, start:stop].flatten(0, 1),
                                             k[:, start:stop].flatten(0, 1),
                                             v[:, start:stop].flatten(0, 1), scale)
            groups.append(context.unflatten(0, (-1, stop - start)))
        return concat_in_groups(groups, dim=1).flatten(0, 1)

    def forward(self, q, k, v):
        scale = q.shape[-1] ** -0.5
        if self.num_bands is not None:
            return self._time_attention(q, k, v, scale)
        if self.use_matmul:
            return self._matmul_attention(q, k, v, scale)
        sim = einsum('b h i d, b h j d -> b h i j', q, k) * scale
        attn = self.attn_dropout(sim.softmax(dim=-1))
        return einsum('b h i j, b h j d -> b h i d', attn, v)


class RMSNorm(Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class FeedForward(Module):
    def __init__(
            self,
            dim,
            mult=4,
            dropout=0.
    ):
        super().__init__()
        dim_inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, dim_inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_inner, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(Module):
    def __init__(
            self,
            dim,
            heads=8,
            dim_head=64,
            dropout=0.,
            rotary_embed=None,
    ):
        super().__init__()
        self.heads = heads
        dim_inner = heads * dim_head

        self.rotary_embed = rotary_embed
        self.attend = Attend(dropout=dropout)

        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)

        self.to_gates = nn.Linear(dim, heads)

        self.to_out = nn.Sequential(
            nn.Linear(dim_inner, dim, bias=False),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.norm(x)

        if hasattr(self, 'to_qkv_gate'):
            qkv, gates = self.to_qkv_gate(x).split([self.to_qkv_gate.out_features - self.heads, self.heads], dim=-1)
        else:
            qkv, gates = self.to_qkv(x), self.to_gates(x)
        q, k, v = rearrange(qkv, 'b n (qkv h d) -> qkv b h n d', qkv=3, h=self.heads)

        if getattr(self.rotary_embed, 'export_rotary', False):
            q, k = rotate(q, k, self.rotary_embed)
        else:
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)
        out = self.attend(q, k, v)

        out = out * rearrange(gates, 'b n h -> b h n 1').sigmoid()

        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(Module):
    def __init__(
            self,
            *,
            dim,
            depth,
            dim_head=64,
            heads=8,
            attn_dropout=0.,
            ff_dropout=0.,
            ff_mult=4,
            norm_output=True,
            rotary_embed=None,
    ):
        super().__init__()
        self.layers = ModuleList([])

        for _ in range(depth):
            attn = Attention(
                dim=dim,
                dim_head=dim_head,
                heads=heads,
                dropout=attn_dropout,
                rotary_embed=rotary_embed,
            )

            self.layers.append(ModuleList([
                attn,
                FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout)
            ]))

        self.norm = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x):

        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)


class BandSplit(Module):
    def __init__(
            self,
            dim,
            dim_inputs: Tuple[int, ...]
    ):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.band_slices = tuple(pairwise(accumulate(dim_inputs, initial=0)))
        self.to_features = ModuleList([])

        for dim_in in dim_inputs:
            net = nn.Sequential(
                RMSNorm(dim_in),
                nn.Linear(dim_in, dim)
            )

            self.to_features.append(net)

    def forward(self, x):
        outs = [to_feature(band) for band, to_feature in zip(slice_bands(x, self.band_slices), self.to_features)]
        return stack_in_groups(outs, dim=-2)


def MLP(dim_in, dim_out, dim_hidden, num_hidden_layers):
    net = []
    dims = (dim_in, *((dim_hidden,) * num_hidden_layers), dim_out)

    for ind, (layer_dim_in, layer_dim_out) in enumerate(zip(dims[:-1], dims[1:])):
        is_last = ind == (len(dims) - 2)

        net.append(nn.Linear(layer_dim_in, layer_dim_out))

        if is_last:
            continue

        net.append(nn.Tanh())

    return nn.Sequential(*net)


class MaskEstimator(Module):
    def __init__(
            self,
            dim,
            dim_inputs: Tuple[int, ...],
            num_hidden_layers,
            mlp_expansion_factor=4
    ):
        super().__init__()
        self.to_freqs = ModuleList([])
        dim_hidden = dim * mlp_expansion_factor

        for dim_in in dim_inputs:

            mlp = nn.Sequential(
                MLP(dim, dim_in * 2, dim_hidden, num_hidden_layers),
                nn.GLU(dim=-1)
            )

            self.to_freqs.append(mlp)

    def forward(self, x):
        outs = [mlp(x.select(-2, band)) for band, mlp in enumerate(self.to_freqs)]
        return concat_in_groups(outs, dim=-1)
