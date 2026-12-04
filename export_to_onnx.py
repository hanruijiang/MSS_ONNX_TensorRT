"""Export PyTorch checkpoints to spectral-core ONNX graphs."""
import argparse
import os
import torch
from file_utils import temporary_directory
from onnx_opset import DEFAULT_ONNX_OPSET_VERSION, require_onnx_support, require_opset
from utils import MODEL_TYPES, load_config, load_core, chunk_size
from models.preprocess import make_processor
from models_without_stft.optimization import optimize_model, prepare_positions


def export_model_to_onnx(config, model, model_type, output_path, opset_version=None, device='cpu', *,
                         optimization='off', group_size=4, shape_mode='dynamic',
                         export_chunk_size=None, batch_size=None, quantization='none', ffn_only=False):
    if opset_version is None:
        opset_version = DEFAULT_ONNX_OPSET_VERSION
    require_onnx_support(opset_version)
    options = dict(optimization=optimization, group_size=group_size, shape_mode=shape_mode,
                   export_chunk_size=export_chunk_size, batch_size=batch_size)
    if quantization == 'none':
        return _export_fp32(config, model, model_type, output_path, opset_version, device, **options)

    from convert_onnx_precision import QUANTIZATION_BITS, convert_precision
    from optimize_onnx import optimize_graph

    if quantization not in QUANTIZATION_BITS:
        raise ValueError(f'Unknown quantization: {quantization}')
    if optimization != 'safe':
        raise ValueError('Quantized export requires --optimization safe')
    output_dir = os.path.dirname(output_path) or '.'
    os.makedirs(output_dir, exist_ok=True)
    with temporary_directory(output_dir) as tmp:
        fp32 = os.path.join(tmp, 'fp32.onnx')
        optimized = os.path.join(tmp, 'optimized.onnx')
        _export_fp32(config, model, model_type, fp32, opset_version, device, **options)
        optimize_graph(fp32, optimized, opset_version=opset_version)
        return convert_precision(optimized, output_path, quantization=quantization,
                                 ffn_only=ffn_only, opset_version=opset_version)


@torch.no_grad()
def _export_fp32(config, model, model_type, output_path, opset_version, device, *,
                 optimization, group_size, shape_mode, export_chunk_size, batch_size):
    import onnx
    if model_type == 'scnet_roformer' and shape_mode != 'static':
        raise ValueError('SCNet-Roformer requires --shape_mode static')
    roformer = model_type == 'bs_roformer'
    output_path = os.fspath(output_path)
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    if shape_mode not in ('static', 'dynamic'):
        raise ValueError('shape_mode must be static or dynamic')
    processor = make_processor(config, model_type)
    dynamic = shape_mode == 'dynamic'
    size = export_chunk_size if export_chunk_size is not None else chunk_size(config)
    # Short examples limit the attention buffers used during export.
    if roformer and dynamic and export_chunk_size is None:
        size = min(size, 65536)
    batch = batch_size if batch_size is not None else 1
    if size <= 0 or batch <= 0:
        raise ValueError('chunk and batch size must be positive')
    x = processor.stft(torch.randn(batch, 2, size, device=device))
    time_axis = 1
    export_input = x
    dynamic_shapes = None
    if dynamic:
        # torch.export specializes example dimensions of size one.
        if batch == 1:
            export_input = x.expand(2, *x.shape[1:]).contiguous()
        # A named dynamic hint lets Dynamo infer bounds imposed by CUDA kernels.
        axes = {0: 'batch'}
        if roformer:
            axes[time_axis] = torch.export.Dim('time_frames', min=1)
        dynamic_shapes = (axes,)
    model, report = optimize_model(model, model_type, mode=optimization, group_size=group_size)
    if roformer and (dynamic or optimization == 'safe'):
        prepare_positions(model, x.shape[time_axis], static_time=not dynamic, precompute=optimization == 'safe')
    print('Structural optimization:', report)
    time_attention = ([attention.attend for time, _ in model.layers
                       for attention, _ in time.layers] if roformer else [])
    program = torch.onnx.export(model, (export_input,), input_names=['input'], output_names=['output'],
                                opset_version=opset_version, dynamo=True,
                                dynamic_shapes=dynamic_shapes, optimize=True)
    require_opset(program.model.opset_imports.get(''), opset_version, 'Exporter output')
    if roformer:
        from bound_onnx_attention import bound_time_attention
        from convert_onnx_precision import BOUNDED_ATTENTION_METADATA

        with temporary_directory(os.path.dirname(output_path) or '.') as tmp:
            unbounded_path = os.path.join(tmp, 'unbounded.onnx')
            program.save(unbounded_path, external_data=False)
            graph = onnx.load(unbounded_path)
            count = bound_time_attention(graph, len(model.band_split.dim_inputs), len(time_attention))
            entry = graph.metadata_props.add()
            entry.key, entry.value = BOUNDED_ATTENTION_METADATA, '1'
            onnx.save(graph, output_path)
            print(f'Grouped {count} time attention nodes in pairs of bands')
    else:
        program.save(output_path, external_data=False)
    onnx.checker.check_model(output_path)
    print(f'Exported: {output_path}')


def main():
    from convert_onnx_precision import QUANTIZATION_BITS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_type', choices=MODEL_TYPES, required=True)
    p.add_argument('--config_path', required=True)
    p.add_argument('--checkpoint_path', required=True)
    p.add_argument('--output_path', required=True, help='Output path with a suffix applied when quantizing')
    p.add_argument('--opset_version', type=int, default=DEFAULT_ONNX_OPSET_VERSION)
    p.add_argument('--force_cpu', action='store_true')
    p.add_argument('--optimization', choices=['off', 'safe'], default='off')
    p.add_argument('--group_size', type=int, default=4)
    p.add_argument('--shape_mode', choices=['static', 'dynamic'], default='dynamic')
    p.add_argument('--chunk_size', type=int)
    p.add_argument('--batch_size', type=int)
    p.add_argument('--quantization', choices=('none', *QUANTIZATION_BITS), default='none',
                   help='Quantize selected projection weights (requires --optimization safe)')
    p.add_argument('--ffn_only', action='store_true', help='Quantize only feed-forward weights')
    args = p.parse_args()
    if args.quantization != 'none' and args.optimization != 'safe':
        p.error('quantized export requires --optimization safe')
    config = load_config(args.model_type, args.config_path)
    device = 'cpu' if args.force_cpu or not torch.cuda.is_available() else 'cuda'
    model = load_core(args.model_type, config, args.checkpoint_path)
    export_model_to_onnx(config, model, args.model_type, args.output_path, args.opset_version, device,
                         optimization=args.optimization, group_size=args.group_size,
                         shape_mode=args.shape_mode, export_chunk_size=args.chunk_size,
                         batch_size=args.batch_size, quantization=args.quantization, ffn_only=args.ffn_only)


if __name__ == '__main__':
    main()
