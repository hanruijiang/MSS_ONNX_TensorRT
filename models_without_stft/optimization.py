"""Spectral-core export optimizations."""
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F
from models_without_stft.roformer_common import concat_in_groups, slice_bands, stack_in_groups


# Group equal-width bands to limit temporary activations.
def _groups(keys, group_size):
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    for indices in groups.values():
        for start in range(0, len(indices), group_size):
            yield tuple(indices[start:start + group_size])


class PackedLinear(nn.Module):
    """Independent per-band affine transforms, evaluated by batched GEMM."""

    def __init__(self, linears):
        super().__init__()
        self.register_buffer('weight', torch.stack([
            layer.weight.detach().transpose(0, 1) for layer in linears
        ]).contiguous())
        self.register_buffer('bias', torch.stack([
            layer.bias.detach() for layer in linears
        ]).unsqueeze(1) if linears[0].bias is not None else None)

    def forward(self, x):
        # [bands, ..., input_features] -> [bands, tokens, input_features]
        flat = x.reshape(x.shape[0], -1, x.shape[-1])
        if self.bias is None:
            out = torch.matmul(flat, self.weight)
        else:
            out = torch.matmul(flat, self.weight) + self.bias
        return out.reshape(*x.shape[:-1], self.weight.shape[-1])


class _BandGroup(nn.Module):
    def __init__(self, indices, nets):
        super().__init__()
        self.indices = indices
        self.scale = nets[0][0].scale
        self.register_buffer('gamma', torch.stack([
            net[0].gamma.detach() for net in nets
        ]))
        self.linear = PackedLinear([net[1] for net in nets])

    def forward(self, splits):
        x = stack_in_groups([splits[i] for i in self.indices], dim=0)
        gamma = self.gamma.reshape(self.gamma.shape[0], *([1] * (x.ndim - 2)), self.gamma.shape[1])
        x = F.normalize(x, dim=-1) * self.scale * gamma
        return self.linear(x)


class PackedBandSplit(nn.Module):
    def __init__(self, original, group_size=4):
        super().__init__()
        self.dim_inputs = original.dim_inputs
        self.band_slices = original.band_slices
        self.groups = nn.ModuleList([
            _BandGroup(indices, [original.to_features[i] for i in indices])
            for indices in _groups(self.dim_inputs, group_size)
        ])

    def forward(self, x):
        splits = slice_bands(x, self.band_slices)
        outs = [None] * len(self.dim_inputs)
        for group in self.groups:
            for index, value in zip(group.indices, group(splits).unbind(0)):
                outs[index] = value
        return stack_in_groups(outs, dim=-2)


class _MaskGroup(nn.Module):
    def __init__(self, indices, nets):
        super().__init__()
        self.indices = indices
        layers = []
        for position, layer in enumerate(nets[0][0]):
            if type(layer) is nn.Linear:
                layers.append(PackedLinear([net[0][position] for net in nets]))
            else:
                layers.append(layer)
        layers.append(nn.GLU(dim=-1))
        self.net = nn.Sequential(*layers)

    def forward(self, bands):
        return self.net(stack_in_groups([bands[i] for i in self.indices], dim=0))


def _mask_signature(net):
    return tuple((type(layer), layer.in_features, layer.out_features, layer.bias is not None)
                 if type(layer) is nn.Linear else (type(layer),)
                 for layer in net[0])


class PackedMaskEstimator(nn.Module):
    def __init__(self, original, group_size=4):
        super().__init__()
        self.num_bands = len(original.to_freqs)
        self.groups = nn.ModuleList([
            _MaskGroup(indices, [original.to_freqs[i] for i in indices])
            for indices in _groups([_mask_signature(net) for net in original.to_freqs], group_size)
        ])

    def forward(self, x):
        bands = tuple(x.select(-2, band) for band in range(self.num_bands))
        outs = [None] * self.num_bands
        for group in self.groups:
            for index, value in zip(group.indices, group(bands).unbind(0)):
                outs[index] = value
        return concat_in_groups(outs, dim=-1)


def _fuse_qkv_gate(attn):
    qkv, gate = attn.to_qkv, attn.to_gates
    fused = nn.Linear(qkv.in_features, qkv.out_features + gate.out_features,
                      bias=True, device=qkv.weight.device, dtype=qkv.weight.dtype)
    fused.weight.copy_(torch.cat((qkv.weight, gate.weight), dim=0))
    fused.bias.zero_()
    fused.bias[qkv.out_features:].copy_(gate.bias)
    attn.to_qkv_gate = fused.requires_grad_(False).eval()
    del attn.to_qkv
    del attn.to_gates


@torch.no_grad()
def optimize_model(model, model_type, *, mode='safe', group_size=4):
    """Pack compatible projections and remove dropout for ONNX export."""
    if mode not in ('off', 'safe'):
        raise ValueError(f'Unsupported optimization mode: {mode}')
    if group_size < 1:
        raise ValueError('group_size must be positive')
    if mode == 'off' or getattr(model, '_inference_optimized', False):
        return model, []
    model.eval()
    report = []
    if model_type == 'bs_roformer':
        from models_without_stft.roformer_common import Attention, BandSplit, MaskEstimator
        group_size = min(group_size, 8)
        count = 0
        for module in list(model.modules()):
            if type(module) is Attention:
                _fuse_qkv_gate(module)
                module.attend.use_matmul = True
                count += 1
        if count:
            report.append(f'QKV+Gate attention: {count}')
        if type(model.band_split) is BandSplit:
            model.band_split = PackedBandSplit(model.band_split, group_size).eval()
            report.append(f'BandSplit packed groups: {len(model.band_split.groups)}')
        for i, estimator in enumerate(model.mask_estimators):
            if type(estimator) is MaskEstimator:
                model.mask_estimators[i] = PackedMaskEstimator(estimator, group_size).eval()
        report.append(f'MaskEstimator heads: {len(model.mask_estimators)}')
    count = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if type(child) is nn.Dropout:
                setattr(parent, name, nn.Identity())
                count += 1
    if count:
        report.append(f'Dropout identities: {count}')
    model._inference_optimized = True
    return model, report


@torch.no_grad()
def prepare_positions(model, frames, *, static_time, precompute=True):
    """Prepare shared frequency-axis and optional time-axis position tables."""
    from models_without_stft.roformer_common import prepare_rotary

    bands = len(model.band_split.dim_inputs)
    lengths = (frames if static_time and precompute else None, bands if precompute else None)
    for transformer, length in zip(model.layers[0], lengths):
        attention = transformer.layers[0][0]
        prepare_rotary(attention.rotary_embed, length)

