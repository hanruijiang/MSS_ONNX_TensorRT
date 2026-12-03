"""Spectral preprocessing and waveform reconstruction."""
import math

import torch
from einops import rearrange


class STFT:
    """MDX23C channel-major real/imaginary planes."""
    def __init__(self, config):
        self.n_fft = config.n_fft
        self.hop = config.hop_length
        self.dim_f = config.dim_f

    def stft(self, audio):
        b, c, self.length = audio.shape
        self.window = torch.hann_window(self.n_fft, device=audio.device)
        z = torch.stft(audio.reshape(b*c, -1), self.n_fft, self.hop,
                       window=self.window, return_complex=True)
        return rearrange(torch.view_as_real(z), '(b c) f t r -> b (c r) f t',
                         b=b, c=c)[..., :self.dim_f, :].contiguous()

    def istft(self, output):
        b, _, f, _ = output.shape
        output = torch.nn.functional.pad(output, (0, 0, 0, self.n_fft//2+1-f))
        z = torch.view_as_complex(rearrange(output, 'b (c r) f t -> (b c) f t r', r=2).contiguous())
        wave = torch.istft(z, self.n_fft, self.hop, window=self.window, length=self.length)
        return wave.reshape(b, 1, 2, self.length)


class RoformerProcessor:
    """Frequency-major stereo features; mask application stays outside ONNX."""
    def __init__(self, config):
        m = config.model
        self.kwargs = dict(n_fft=m.stft_n_fft, hop_length=m.stft_hop_length,
                           win_length=m.stft_win_length, normalized=m.get('stft_normalized', False))
        self.channels = 2 if m.stereo else 1
        self.zero_dc = m.get('zero_dc', True)

    def stft(self, audio):
        b, c, self.length = audio.shape
        if c != self.channels:
            raise ValueError(f'Expected {self.channels} channels, got {c}')
        self.window = torch.hann_window(self.kwargs['win_length'], device=audio.device)
        z = torch.stft(audio.reshape(b*c, -1), **self.kwargs,
                       window=self.window, return_complex=True)
        self.spectrum = rearrange(z, '(b c) f t -> b (f c) t', b=b, c=c)
        x = torch.view_as_real(self.spectrum)
        return rearrange(x, 'b f t r -> b t (f r)').contiguous()

    def istft(self, output):
        mask = torch.view_as_complex(output.contiguous())
        b, stems, _, _ = mask.shape
        masked = rearrange(self.spectrum.unsqueeze(1) * mask, 'b s (f c) t -> (b s c) f t', c=self.channels)
        if self.zero_dc:
            masked[:, 0, :] = 0
        wave = torch.istft(masked, **self.kwargs, window=self.window, length=self.length)
        return wave.reshape(b, stems, self.channels, self.length)


class SCNetProcessor:
    def __init__(self, config):
        self.n_fft = config.model.nfft
        self.hop = config.model.hop_size
        self.channels = config.model.audio_channels

    def stft(self, audio):
        b, c, self.length = audio.shape
        frames = math.ceil(self.length / self.hop) + self.n_fft // self.hop - 1
        frames += frames % 2
        pad_left = self.n_fft - self.hop
        pad_right = (frames - 1) * self.hop + self.n_fft - pad_left - self.length
        self.window = (0.5 * (1 - torch.cos(2 * math.pi * (torch.arange(self.n_fft, device=audio.device, dtype=torch.float64) + 1) / (self.n_fft + 1)))).float()
        padded = torch.nn.functional.pad(audio, (pad_left, pad_right)).reshape(b*c, -1)
        self.spectrum = torch.stft(padded, self.n_fft, self.hop, window=self.window, center=False, return_complex=True)[:, :-1].reshape(b, c, -1, frames)
        return torch.view_as_real(self.spectrum).permute(0, 1, 4, 2, 3).reshape(b, c*2, -1, frames).contiguous()

    def istft(self, output):
        b, stems, _, f, t = output.shape
        mask = torch.view_as_complex(output.reshape(b, stems, self.channels, 2, f, t).permute(0, 1, 2, 4, 5, 3).contiguous())
        z = torch.nn.functional.pad((self.spectrum.unsqueeze(1) * mask).reshape(-1, f, t), (0, 0, 0, 1))
        frames = torch.fft.irfft(z, n=self.n_fft, dim=1) * self.window[:, None]
        total = (t - 1) * self.hop + self.n_fft
        fold = dict(output_size=(1, total), kernel_size=(1, self.n_fft), stride=(1, self.hop))
        wave = torch.nn.functional.fold(frames, **fold).reshape(b, stems, self.channels, total)
        envelope = torch.nn.functional.fold((self.window ** 2)[None, :, None].expand(1, -1, t), **fold).reshape(total)
        start = self.n_fft - self.hop
        return wave[..., start:start+self.length] / envelope[start:start+self.length]


def make_processor(config, model_type):
    if model_type == 'scnet_roformer':
        return SCNetProcessor(config)
    if model_type == 'bs_roformer':
        return RoformerProcessor(config)
    if model_type == 'mdx23c':
        return STFT(config.audio)
    raise ValueError(f'Unknown model type: {model_type}')


def spectral_input_shape(config, model_type, size, batch=1):
    """Compute the spectral-core input shape from the audio chunk size."""
    processor = make_processor(config, model_type)
    if isinstance(processor, SCNetProcessor):
        frames = math.ceil(size / processor.hop) + processor.n_fft // processor.hop - 1
        frames += frames % 2
        return (batch, processor.channels * 2, processor.n_fft // 2, frames)
    if isinstance(processor, STFT):
        n_fft, hop = processor.n_fft, processor.hop
    else:
        n_fft, hop = processor.kwargs['n_fft'], processor.kwargs['hop_length']
    if size <= n_fft // 2:
        raise ValueError(f'chunk_size must exceed {n_fft // 2} for centered STFT')
    if hop < 1:
        raise ValueError('STFT hop must be positive')
    frames = 1 + (size + 2 * (n_fft // 2) - n_fft) // hop
    if isinstance(processor, STFT):
        return (batch, 4, processor.dim_f, frames)
    return (batch, frames, (n_fft // 2 + 1) * processor.channels * 2)
