"""SCNet-Roformer spectral core."""
import math
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn import Module, ModuleList


class RotaryEmbedding(Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        self.register_buffer("freqs", freqs, persistent=False)
        self.interpolate_factor = 1.
        self.cache = {}


def _pair_swap(t: torch.Tensor) -> torch.Tensor:
    return t.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)


def exact_rotary_angles(rotary, seq_len: int, device) -> torch.Tensor:
    key = f"exact_angles:{seq_len}:{device}"
    angles = rotary.cache.get(key)
    if angles is None:
        with torch.autocast(device_type=device.type, enabled=False):
            positions = torch.arange(seq_len, device=device, dtype=torch.float32)
            positions = positions / rotary.interpolate_factor
            frequencies = rotary.freqs.detach().to(device=device, dtype=torch.float32)
            angles = (positions[:, None] * frequencies[None, :]).repeat_interleave(2, dim=-1)
        rotary.cache[key] = angles
    return angles


def _exact_rotary_tables(rotary, seq_len: int, device, dtype):
    cache_key = f"exact_cs:{seq_len}:{dtype}:{device}"
    tables = rotary.cache.get(cache_key)
    if tables is None:
        angles = exact_rotary_angles(rotary, seq_len, device)
        with torch.autocast(device_type=device.type, enabled=False):
            sign = torch.ones(angles.shape[-1], device=device, dtype=torch.float32)
            sign[0::2] = -1
            c = angles.cos().to(dtype)
            s = (angles.sin() * sign).to(dtype)
        tables = (c, s)
        rotary.cache[cache_key] = tables
    return tables


def rotate_queries_and_keys_exact(rotary, q: torch.Tensor, k: torch.Tensor):
    c, s = _exact_rotary_tables(rotary, q.shape[-2], q.device, q.dtype)
    return q * c + _pair_swap(q) * s, k * c + _pair_swap(k) * s


class RMSNorm(Module):
    def __init__(self, dim):
        super().__init__()
        self.eps = 1e-8
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        variance = (x.float() * x.float()).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(variance + self.eps).to(dtype=x.dtype)
        return normalized * self.gamma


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
        self.scale = dim_head ** -0.5
        self.dropout = dropout
        dim_inner = heads * dim_head

        self.rotary_embed = rotary_embed

        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)

        self.to_gates = nn.Linear(dim, heads)

        self.to_out = nn.Sequential(
            nn.Linear(dim_inner, dim, bias=False),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.norm(x)

        q, k, v = rearrange(self.to_qkv(x), 'b n (qkv h d) -> qkv b h n d', qkv=3, h=self.heads)
        if self.rotary_embed is not None:
            q, k = rotate_queries_and_keys_exact(self.rotary_embed, q, k)

        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0., scale=self.scale
        )

        gates = self.to_gates(x)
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


class FeatureConversion(nn.Module):
    """Real-valued Fourier transforms along the time axis."""

    def __init__(self, channels, inverse, preserve_amp_dtype=True):
        super().__init__()
        self.inverse = inverse
        self.channels = channels
        self.preserve_amp_dtype = preserve_amp_dtype

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        if self.inverse:
            real, imag = x[:, :self.channels // 2], x[:, self.channels // 2:]
            n = (real.shape[-1] - 1) * 2
            k = torch.arange(real.shape[-1], device=x.device, dtype=x.dtype)
            t = torch.arange(n, device=x.device, dtype=x.dtype)
            angle = (2 * math.pi / n) * k[:, None] * t[None, :]
            weight = torch.where((k == 0) | (k == n // 2), 1., 2.)
            x = (torch.matmul(real * weight, angle.cos()) -
                 torch.matmul(imag * weight, angle.sin())) / math.sqrt(n)
        else:
            n = x.shape[-1]
            t = torch.arange(n, device=x.device, dtype=x.dtype)
            k = torch.arange(n // 2 + 1, device=x.device, dtype=x.dtype)
            angle = (2 * math.pi / n) * t[:, None] * k[None, :]
            x = torch.cat((torch.matmul(x, angle.cos()),
                           -torch.matmul(x, angle.sin())), dim=1) / math.sqrt(n)
        return x.to(dtype) if self.preserve_amp_dtype else x



class DualPathTransformer(nn.Module):
    """
    Dual-Path Transformer in Separation Network.

    Args:
        d_model (int): The number of expected features in the input.
        heads (int): Number of attention heads.
        dim_head (int): Dimension of each attention head.
        ff_mult (int): Expansion factor of the feed-forward layer.
        freq_rotary_embed (RotaryEmbedding): Rotary embedding of the frequency path.
        time_rotary_embed (RotaryEmbedding): Rotary embedding of the time path.
    """

    def __init__(self, d_model, heads, dim_head, ff_mult, freq_rotary_embed, time_rotary_embed):
        super().__init__()

        self.d_model = d_model
        transformer_kwargs = dict(dim=d_model, depth=1, dim_head=dim_head, heads=heads, ff_mult=ff_mult)
        self.norm_layers = nn.ModuleList([nn.GroupNorm(1, d_model) for _ in range(2)])
        self.freq_layer = Transformer(rotary_embed=freq_rotary_embed, **transformer_kwargs)
        self.time_layer = Transformer(rotary_embed=time_rotary_embed, **transformer_kwargs)

    def forward(self, x):
        B, C, F, T = x.shape

        # Frequency-path
        original_x = x
        x = self.norm_layers[0](x)
        x = x.permute(0, 3, 2, 1).reshape(B * T, F, C)
        x = self.freq_layer(x)
        x = x.view(B, T, F, C).permute(0, 3, 2, 1)
        x = x + original_x

        # Time-path
        original_x = x
        x = self.norm_layers[1](x)
        x = x.permute(0, 2, 3, 1).reshape(B * F, T, C)
        x = self.time_layer(x)
        x = x.view(B, F, T, C).permute(0, 3, 1, 2)
        x = x + original_x

        return x


class SeparationNet(nn.Module):
    """
    Separation network of alternating dual-path layers and feature conversions.

    Args:
    - channels (int): Number input channels.
    - num_layers (int): Number of dual-path layers.
    - heads (int): Number of attention heads.
    - dim_head (int): Dimension of each attention head.
    - ff_mult (int): Expansion factor of the feed-forward layers.
    """

    def __init__(
        self,
        channels,
        num_layers=6,
        heads=8,
        dim_head=64,
        ff_mult=4,
        preserve_amp_dtype=True,
    ):
        super().__init__()

        self.num_layers = num_layers

        freq_rotary_embed = RotaryEmbedding(dim=dim_head)
        time_rotary_embed = RotaryEmbedding(dim=dim_head)

        self.dp_modules = nn.ModuleList([
            DualPathTransformer(
                channels * (2 if i % 2 == 1 else 1),
                heads,
                dim_head,
                ff_mult,
                freq_rotary_embed,
                time_rotary_embed,
            )
            for i in range(num_layers)
        ])

        self.feature_conversion = nn.ModuleList([
            FeatureConversion(
                channels * 2,
                inverse=False if i % 2 == 0 else True,
                preserve_amp_dtype=preserve_amp_dtype,
            )
            for i in range(num_layers)
        ])

    def forward(self, x):
        for i in range(self.num_layers):
            x = self.dp_modules[i](x)
            x = self.feature_conversion[i](x)
        return x


class ConvNeXtBlock(nn.Module):
    """
    ConvNeXt block applied along time.

    Args:
        channels (int): input/output channels.
        expansion (int): channel expansion of the pointwise layers.
        kernel (int): kernel size of the depthwise convolution.
    """

    def __init__(self, channels, expansion=4, kernel=3):
        super().__init__()
        assert kernel % 2 == 1
        self.dwconv = nn.Conv1d(channels, channels, kernel, padding=kernel // 2, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pwconv1 = nn.Linear(channels, channels * expansion)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(channels * expansion, channels)
        self.gamma = nn.Parameter(torch.full((channels,), 1e-6))

    def forward(self, x):
        residual = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = (self.gamma * x).transpose(1, 2)
        return residual + x


class ConvolutionModule(nn.Module):
    """
    Convolution Module in SD block.

    Args:
        channels (int): input/output channels.
        depth (int): number of ConvNeXt blocks.
        expansion (int): channel expansion of the pointwise layers.
        kernel (int): kernel size for the depthwise convolutions.
    """

    def __init__(self, channels, depth=3, expansion=4, kernel=3):
        super().__init__()
        self.layers = nn.ModuleList([ConvNeXtBlock(channels, expansion, kernel) for _ in range(depth)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class FusionLayer(nn.Module):
    """
    A FusionLayer within the decoder.

    Args:
    - channels (int): Number of input channels.
    - kernel_size (int, optional): Kernel size for the convolutional layer, defaults to 3.
    - stride (int, optional): Stride for the convolutional layer, defaults to 1.
    - padding (int, optional): Padding for the convolutional layer, defaults to 1.
    """

    def __init__(self, channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * 2, kernel_size, stride=stride, padding=padding)

    def forward(self, x, skip=None):
        if skip is not None:
            x = x + skip
        x = self.conv(x)
        x = F.glu(x, dim=1)
        return x


class SDlayer(nn.Module):
    """
    Implements a Sparse Down-sample Layer for processing different frequency bands separately.

    Args:
    - channels_in (int): Input channel count.
    - channels_out (int): Output channel count.
    - band_configs (list of dict): Configuration for each frequency band, with keys 'SR', 'stride'
                                   and 'kernel' for proportion, stride and kernel size.
    """

    def __init__(self, channels_in, channels_out, band_configs):
        super().__init__()

        self.convs = nn.ModuleList()
        self.strides = []
        self.kernels = []
        for config in band_configs:
            self.convs.append(
                nn.Conv2d(channels_in, channels_out, (config['kernel'], 1), (config['stride'], 1), (0, 0)))
            self.strides.append(config['stride'])
            self.kernels.append(config['kernel'])

        rates = [config['SR'] for config in band_configs]
        self.split_rates = [sum(rates[:i + 1]) for i in range(len(rates) - 1)]

    def forward(self, x):
        B, C, Fr, T = x.shape
        edges = [0] + [math.ceil(Fr * rate) for rate in self.split_rates] + [Fr]
        splits = list(zip(edges[:-1], edges[1:]))

        outputs = []
        original_lengths = []
        for conv, stride, kernel, (start, end) in zip(self.convs, self.strides, self.kernels, splits):
            extracted = x[:, :, start:end, :]
            original_lengths.append(end - start)
            current_length = extracted.shape[2]

            # padding
            if stride == 1:
                total_padding = kernel - stride
            else:
                total_padding = (stride - current_length % stride) % stride
            pad_left = total_padding // 2
            pad_right = total_padding - pad_left

            padded = F.pad(extracted, (0, 0, pad_left, pad_right))

            output = conv(padded)
            outputs.append(output)

        return outputs, original_lengths


class SUlayer(nn.Module):
    """
    Implements a Sparse Up-sample Layer in decoder with sub-pixel convolutions.

    Args:
    - channels_in: The number of input channels.
    - channels_out: The number of output channels.
    - band_configs: Configuration for each frequency band, with keys 'stride' and 'kernel'.
    """

    def __init__(self, channels_in, channels_out, band_configs):
        super().__init__()

        self.channels_out = channels_out
        self.strides = [config['stride'] for config in band_configs]
        self.kernels = [config['kernel'] for config in band_configs]
        self.up_convs = nn.ModuleList([
            nn.Conv2d(channels_in, channels_out * config['stride'], (config['kernel'], 1))
            for config in band_configs
        ])

    def forward(self, x, lengths, origin_lengths):
        B, C, Fr, T = x.shape
        edges = [0]
        for length in lengths:
            edges.append(edges[-1] + length)

        outputs = []
        for idx, (conv, stride, kernel) in enumerate(zip(self.up_convs, self.strides, self.kernels)):
            band = x[:, :, edges[idx]:edges[idx + 1], :]
            pad_left = (kernel - 1) // 2
            band = F.pad(band, (0, 0, pad_left, kernel - 1 - pad_left))
            out = conv(band)
            bins = out.shape[2]
            out = out.view(B, self.channels_out, stride, bins, T).transpose(2, 3).reshape(
                B, self.channels_out, bins * stride, T)

            # Trim the output symmetrically to the original length
            dist = abs(origin_lengths[idx] - out.shape[2]) // 2
            outputs.append(out[:, :, dist:dist + origin_lengths[idx], :])

        return torch.cat(outputs, dim=2)


class SDblock(nn.Module):
    """
    Implements a simplified Sparse Down-sample block in encoder.

    Args:
    - channels_in (int): Number of input channels.
    - channels_out (int): Number of output channels.
    - band_configs (list of dict): Configuration for the SDlayer specifying band splits and convolutions.
    - conv_config (dict): Configuration for convolution modules applied to each band.
    - depths (list of int): Convolution depths for each frequency band.
    """

    def __init__(self, channels_in, channels_out, band_configs, conv_config, depths, kernel_size=3):
        super().__init__()
        self.SDlayer = SDlayer(channels_in, channels_out, band_configs)

        self.conv_modules = nn.ModuleList([
            ConvolutionModule(channels_out, depth, **conv_config) for depth in depths
        ])
        # Set the kernel_size to an odd number.
        self.globalconv = nn.Conv2d(channels_out, channels_out, kernel_size, 1, (kernel_size - 1) // 2)

    def forward(self, x):
        bands, original_lengths = self.SDlayer(x)
        bands = [
            F.gelu(
                conv(band.permute(0, 2, 1, 3).reshape(-1, band.shape[1], band.shape[3]))
                .view(band.shape[0], band.shape[2], band.shape[1], band.shape[3])
                .permute(0, 2, 1, 3)
            )
            for conv, band in zip(self.conv_modules, bands)

        ]
        lengths = [band.size(-2) for band in bands]
        full_band = torch.cat(bands, dim=2)
        skip = full_band

        output = self.globalconv(full_band)

        return output, skip, lengths, original_lengths


class SCNetRoformer(nn.Module):
    """Map channel-major STFT planes to a complex mask per source."""

    def __init__(self,
                 sources=('vocals', 'bass', 'drums', 'guitar', 'piano', 'other'),
                 audio_channels=2,
                 dims=(16, 32, 64, 128),
                 band_SR=(0.1975, 0.0508, 0.26545, 0.48625),
                 band_stride=(1, 2, 4, 8),
                 band_kernel=(3, 2, 4, 8),
                 conv_depths=(3, 3, 3, 3),
                 conv_expansion=4,
                 conv_kernel=3,
                 num_dplayer=6,
                 heads=8,
                 dim_head=64,
                 ff_mult=4,
                 preserve_amp_dtype=True,
                 ):
        super().__init__()
        self.sources = list(sources)
        band_configs = [
            {'SR': sr, 'stride': stride, 'kernel': kernel}
            for sr, stride, kernel in zip(band_SR, band_stride, band_kernel)
        ]
        conv_config = {
            'expansion': conv_expansion,
            'kernel': conv_kernel,
        }

        self.first_conv = nn.Conv2d(audio_channels * 2, dims[0], 1, bias=False)

        self.encoder = nn.ModuleList()
        for index in range(len(dims) - 1):
            self.encoder.append(SDblock(
                channels_in=dims[index],
                channels_out=dims[index + 1],
                band_configs=band_configs,
                conv_config=conv_config,
                depths=conv_depths
            ))

        self.decoders = nn.ModuleDict()
        for source in self.sources:
            decoder = nn.ModuleList()
            for index in range(len(dims) - 1):
                decoder.insert(0, nn.Sequential(
                    FusionLayer(channels=dims[index + 1]),
                    SUlayer(
                        channels_in=dims[index + 1],
                        channels_out=dims[index] if index != 0 else audio_channels * 4,
                        band_configs=band_configs,
                    )
                ))
            self.decoders[source] = decoder

        self.separation_net = SeparationNet(
            channels=dims[-1],
            num_layers=num_dplayer,
            heads=heads,
            dim_head=dim_head,
            ff_mult=ff_mult,
            preserve_amp_dtype=preserve_amp_dtype,
        )

    def forward(self, x):
        x = self.first_conv(x)

        save_skip = deque()
        save_lengths = deque()
        save_original_lengths = deque()
        for sd_layer in self.encoder:
            x, skip, lengths, original_lengths = sd_layer(x)
            save_skip.append(skip)
            save_lengths.append(lengths)
            save_original_lengths.append(original_lengths)

        x = self.separation_net(x)

        masks = []
        for source in self.sources:
            y = x
            for level, (fusion_layer, su_layer) in enumerate(self.decoders[source]):
                depth = len(save_skip) - 1 - level
                y = fusion_layer(y, save_skip[depth])
                y = su_layer(y, save_lengths[depth], save_original_lengths[depth])
            masks.append(F.glu(y, dim=1))

        return torch.stack(masks, dim=1)
