"""Optimize FP32 ONNX graphs with ORT BASIC and shape inference."""
import argparse
import os
import onnx
import onnxruntime as ort

from file_utils import temporary_directory
from onnx_opset import require_model_opset, require_onnx_support


def optimize_graph(source, output, *, opset_version=None):
    source, output = os.fspath(source), os.fspath(output)
    if os.path.realpath(source) == os.path.realpath(output):
        raise ValueError('Use a separate output path')
    opset_version = require_model_opset(onnx.load(source, load_external_data=False), opset_version,
                                        'ONNX optimization input')
    require_onnx_support(opset_version)
    output_dir = os.path.dirname(output) or '.'
    os.makedirs(output_dir, exist_ok=True)
    with temporary_directory(output_dir) as tmp:
        intermediate = os.path.join(tmp, 'basic.onnx')
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.optimized_model_filepath = intermediate
        # BASIC runs before EP partitioning: constant folding and redundant nodes.
        ort.InferenceSession(source, sess_options=opts, providers=['CPUExecutionProvider'])
        graph = onnx.load(intermediate)
        try:
            require_model_opset(graph, opset_version, 'ONNX BASIC output')
        except ValueError as error:
            print(f'Skipping ONNX BASIC optimization ({error})')
            graph = onnx.load(source)
        graph = onnx.shape_inference.infer_shapes(graph)
        onnx.checker.check_model(graph)
        onnx.save(graph, output)
    print(f'Saved FP32 graph: {output} ({len(graph.graph.node)} nodes)')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--opset_version', type=int, help='Expected ONNX opset (default: read from input)')
    args = p.parse_args()
    optimize_graph(args.input, args.output, opset_version=args.opset_version)


if __name__ == '__main__':
    main()
