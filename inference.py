"""Separate music using ONNX Runtime spectral cores."""
import argparse
import os
import librosa
import numpy as np
import soundfile as sf
import torch
from utils import MODEL_TYPES, load_config, ONNXBackend, demix, normalize_audio, denormalize_audio, chunk_size, inference_batch_size
from models.preprocess import spectral_input_shape


def parse_args(dict_args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model_type', choices=MODEL_TYPES, default='mdx23c')
    parser.add_argument('--config_path', required=dict_args is None)
    parser.add_argument('--input_folder', required=dict_args is None)
    parser.add_argument('--store_dir', required=dict_args is None)
    parser.add_argument('--onnx_model_path', required=dict_args is None)
    parser.add_argument('--force_cpu', action='store_true')
    parser.add_argument('--device_id', type=int, default=0, help='CUDA device index')
    parser.add_argument('--provider', choices=['auto', 'cpu', 'cuda', 'webgpu'], default='auto')
    parser.add_argument('--webgpu_graph_capture', action='store_true')
    parser.add_argument('--webgpu_strict', action='store_true')
    parser.add_argument('--webgpu_layout', choices=['NCHW', 'NHWC'], default='NCHW')
    parser.add_argument('--webgpu_buffer_cache', choices=['disabled', 'lazyRelease', 'simple', 'bucket'], default='bucket')
    parser.add_argument('--chunk_size', type=int)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--extract_instrumental', action='store_true')
    parser.add_argument('--use_tta', action='store_true')
    parser.add_argument('--disable_detailed_pbar', action='store_true')
    parser.add_argument('--flac_file', action='store_true')
    parser.add_argument('--pcm_type', choices=['PCM_16', 'PCM_24'], default='PCM_24')
    args = parser.parse_args(None if dict_args is None else [])
    if dict_args is not None:
        unknown = set(dict_args) - vars(args).keys()
        if unknown:
            raise ValueError(f'Unknown inference arguments: {", ".join(sorted(unknown))}')
        vars(args).update(dict_args)
        for name in ('config_path', 'input_folder', 'store_dir', 'onnx_model_path'):
            if not getattr(args, name):
                raise ValueError(f'--{name} is required')
    return args


def proc_folder(dict_args=None):
    args = parse_args(dict_args)
    config = load_config(args.model_type, args.config_path)
    if args.chunk_size is not None:
        config.inference.chunk_size = args.chunk_size
    if args.batch_size is not None:
        config.inference.batch_size = args.batch_size
    if args.force_cpu and args.provider not in ('auto', 'cpu'):
        raise ValueError('--force_cpu conflicts with explicit GPU provider')
    if args.provider == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA provider requires CUDA-enabled PyTorch for preprocessing')
    device = torch.device('cpu' if args.force_cpu or args.provider in ('cpu', 'webgpu')
                          or not torch.cuda.is_available() else f'cuda:{args.device_id}')
    model = ONNXBackend(args.onnx_model_path, device, provider=args.provider,
                        graph_capture=args.webgpu_graph_capture,
                        strict_webgpu=args.webgpu_strict, layout=args.webgpu_layout,
                        buffer_cache=args.webgpu_buffer_cache)
    batch = inference_batch_size(config, model)
    model.validate_shape(spectral_input_shape(config, args.model_type, chunk_size(config), batch))
    output = args.store_dir
    os.makedirs(output, exist_ok=True)
    rate = int(config.audio.get('sample_rate', 44100))
    paths = sorted(os.path.join(args.input_folder, p) for p in os.listdir(args.input_folder)
                   if os.path.isfile(os.path.join(args.input_folder, p))
                   and os.path.splitext(p)[1].lower() in {'.wav','.flac','.mp3','.ogg','.m4a','.aac','.aiff'})
    if not paths:
        raise ValueError('No supported audio files found')
    if len({os.path.splitext(os.path.basename(p))[0] for p in paths}) != len(paths):
        raise ValueError('Input files must have unique stems to avoid overwriting outputs')
    written = []
    for path in paths:
        mix, _ = librosa.load(path, sr=rate, mono=False)
        if mix.ndim == 1:
            mix = np.stack([mix, mix])
        if mix.shape[0] != 2:
            raise ValueError(f'Expected mono or stereo audio: {path}')
        original = mix
        norm = None
        if config.inference.get('normalize', False):
            mix, norm = normalize_audio(mix)
        def separate(audio):
            return demix(config, model, audio, device, args.model_type,
                         pbar=not args.disable_detailed_pbar)
        stems = separate(mix)
        if args.use_tta:
            swapped = separate(mix[::-1].copy())
            inverted = separate(-mix)
            stems = {name: (audio + swapped[name][::-1] - inverted[name]) / 3
                     for name, audio in stems.items()}
        if norm:
            stems = {name: denormalize_audio(audio, norm) for name, audio in stems.items()}
        if args.extract_instrumental:
            stems['instrumental'] = original - stems['vocals']
        for stem, audio in stems.items():
            ext = 'flac' if args.flac_file else 'wav'
            target = os.path.join(output, f'{os.path.splitext(os.path.basename(path))[0]}_{stem}.{ext}')
            sf.write(target, audio.T, rate, subtype=args.pcm_type if args.flac_file else 'FLOAT')
            written.append(target)
        print(f'Processed {os.path.basename(path)}')
    return written


if __name__ == '__main__':
    proc_folder()
