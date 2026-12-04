"""Convert or quantize spectral-core compute kernels with FP32 graph I/O."""
import argparse
from collections import Counter
import logging
import os
import re

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from file_utils import quantized_output_path, temporary_directory
from onnx_opset import require_model_opset, require_onnx_support


FP16_OPS = {'Conv', 'ConvTranspose', 'MatMul', 'Gemm', 'Gelu', 'Relu', 'Tanh', 'Sigmoid'}
FP16_LAYOUT_OPS = {'Concat', 'Reshape', 'Transpose'}
QUANTIZATION_BITS = {'int8': 8, 'int4': 4}
QUANTIZATION_BLOCK_SIZE = 64
ATTENTION_MIN_OPSET = 23
BOUNDED_ATTENTION_METADATA = 'mss.bounded_attention'
ATTENTION_LAYOUT_OPS = {'Cast', 'Flatten', 'Gather', 'Identity', 'Reshape', 'Slice', 'Split',
                        'Squeeze', 'Transpose', 'Unsqueeze'}
QKV_ROPE_OPS = (ATTENTION_LAYOUT_OPS - {'Cast'}) | {'Add', 'Concat', 'Div', 'Mul', 'Neg', 'Sub'}


def _matches(node, op):
    return node is not None and not node.domain and node.op_type == op


def _attributes(node):
    return {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}


def _attention_matmuls(graph, producers):
    for context in graph.node:
        if not _matches(context, 'MatMul'):
            continue
        softmax = producers.get(context.input[0])
        if not _matches(softmax, 'Softmax') or _attributes(softmax).get('axis', -1) not in (-1, 3):
            continue
        score = producers.get(softmax.input[0])
        bias = None
        if _matches(score, 'Add'):
            a, b = score.input
            if _matches(producers.get(b), 'MatMul'):
                a, b = b, a
            score, bias = producers.get(a), b
        if _matches(score, 'MatMul'):
            yield context, softmax, score, bias


def _attention(graph, tensors, types, initializers, blocked_ops, blocked_nodes, unique):
    """Match rank-four attention with optional position bias."""
    producers = {name: node for node in graph.node for name in node.output}
    uses = Counter(name for node in graph.node for name in node.input)
    uses.update(value.name for value in graph.output)

    indices = {}

    def index(values):
        if values not in indices:
            name = unique('attention_indices')
            initializers[name] = helper.make_tensor(name, TensorProto.INT64, [len(values)], values)
            indices[values] = name
        return indices[values]

    replacements, removed = {}, set()
    for context, softmax, score, bias in _attention_matmuls(graph, producers):
        probability, value = context.input
        logits = softmax.input[0]
        pattern = [softmax, context, score]
        intermediate = [probability, logits]
        if bias is not None:
            if types.get(bias) != TensorProto.FLOAT:
                continue
            pattern.append(producers[logits])
            intermediate.append(score.output[0])
        query, transposed_key = score.input
        transpose = producers.get(transposed_key)
        direct = _matches(transpose, 'Transpose') and _attributes(transpose).get('perm') == [0, 1, 3, 2]
        key = transpose.input[0] if direct else transposed_key
        if direct and uses[transposed_key] == 1:
            intermediate.append(transposed_key)
            pattern.append(transpose)
        if (any(uses[name] != 1 for name in intermediate)
                or any(node.op_type in blocked_ops or node.name in blocked_nodes for node in pattern)):
            continue
        if any(types.get(name) != TensorProto.FLOAT or name not in tensors
               or len(tensors[name].shape.dim) != 4 for name in (query, key, value, context.output[0])):
            continue
        if bias is not None:
            bias_shape = initializers[bias].dims if bias in initializers else [
                dim.dim_value for dim in tensors[bias].shape.dim
            ]
            lengths = (tensors[query].shape.dim[-2].dim_value,
                       tensors[key].shape.dim[-2 if direct else -1].dim_value)
            # ORT Attention requires both sequence axes of the mask to match.
            if not all(lengths) or tuple(bias_shape[-2:]) != lengths:
                continue
        query_dim = tensors[query].shape.dim[-1]
        value_dim = tensors[value].shape.dim[-1]
        query_width, value_width = query_dim.dim_value, value_dim.dim_value
        same_symbol = query_dim.dim_param and query_dim.dim_param == value_dim.dim_param
        if not (same_symbol or 0 < value_width <= query_width):
            continue
        prefix = []
        if not direct:
            # Some exporters apply the scale after transposing K.
            key = unique(transposed_key + '_attention_key')
            prefix.append(helper.make_node('Transpose', [transposed_key], [key], perm=[0, 1, 3, 2]))
            types[key] = TensorProto.FLOAT
        output = context.output[0]
        crop = None
        if query_width != value_width:
            # Match the V head width to Q and K for the CUDA Attention kernel.
            padded_value = unique(value + '_attention_value')
            pads = index((0, 0, 0, 0, 0, 0, 0, query_width - value_width))
            prefix.append(helper.make_node('Pad', [value, pads], [padded_value]))
            types[padded_value] = TensorProto.FLOAT
            value = padded_value
            output = unique(output + '_attention_context')
            types[output] = TensorProto.FLOAT
            crop = helper.make_node('Slice', [output, index((0,)), index((value_width,)), index((-1,))],
                                    context.output)
        # Q and K already include positional encoding and scaling.
        inputs = [query, key, value] if bias is None else [query, key, value, bias]
        attention = helper.make_node('Attention', inputs, [output],
                                     name=context.name, scale=1.0, softmax_precision=TensorProto.FLOAT)
        replacements[context.output[0]] = (prefix, attention, crop)
        removed.update(intermediate)
    return replacements, removed


def _matrix_linears(graph, weights):
    return {node.output[0]: node for node in graph.node
            if not node.domain and node.op_type in ('MatMul', 'Gemm')
            and node.input[1] in weights and len(weights[node.input[1]].dims) == 2}


def _linear_targets(graph):
    def in_feed_forward(node):
        name = node.name
        if ((name.startswith('/layers.') and '/net/' in name) or '/tdf/' in name or '/mlp/' in name):
            return True
        scopes = next((prop.value for prop in node.metadata_props if prop.key == 'pkg.torch.onnx.name_scopes'), '')
        return '.tdf.' in scopes or '.mlp.' in scopes or bool(re.search(r"'layers\.[\w.]*\.net[.']", scopes))

    weights = {weight.name: weight for weight in graph.initializer}
    linears = _matrix_linears(graph, weights)
    targets = {name for name, node in linears.items() if in_feed_forward(node)}
    # ORT can replace a static MatMul and bias with a Gemm wrapped in reshapes.
    # Find feed-forward layers by the two projections around GELU in either form.
    producers = {name: node for node in graph.node for name in node.output}
    for name, down in linears.items():
        activation = down.input[0]
        while _matches(producers.get(activation), 'Reshape'):
            activation = producers[activation].input[0]
        if not (re.fullmatch(r'gelu(?:_\d+)?', activation) or _matches(producers.get(activation), 'Gelu')):
            continue
        pending, seen, upstream = [activation], set(), set()
        while pending:
            value = pending.pop()
            if value in seen:
                continue
            seen.add(value)
            node = producers.get(value)
            if value in linears:
                upstream.add(value)
            elif _matches(node, 'Reshape'):
                pending.append(node.input[0])
            elif node is not None and not node.domain and node.op_type in ('Add', 'Mul', 'Div', 'Erf', 'Gelu'):
                pending.extend(node.input)
        if len(upstream) == 1:
            up_name = upstream.pop()
            up_dims = tuple(weights[linears[up_name].input[1]].dims)
            down_dims = tuple(weights[down.input[1]].dims)
            if up_dims == down_dims[::-1] or up_dims == down_dims:
                targets.update((name, up_name))
    return targets


def _attention_projection_targets(graph, weights):
    """Find QKV and output projections by following the attention data flow."""
    producers = {name: node for node in graph.node for name in node.output}
    linears = _matrix_linears(graph, weights)
    pending, context_outputs = [], set()
    for context, _, score, _ in _attention_matmuls(graph, producers):
        if score.input[1] not in weights and context.input[1] not in weights:
            pending.extend((*score.input, context.input[1]))
            context_outputs.add(context.output[0])
    for node in graph.node:
        if _matches(node, 'Attention'):
            pending.extend(node.input[:3])
            context_outputs.add(node.output[0])

    targets, seen = set(), set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        node = producers.get(value)
        if value in linears:
            targets.add(value)
        elif node is not None and not node.domain:
            if node.op_type in ATTENTION_LAYOUT_OPS:
                pending.append(node.input[0])
            elif node.op_type in ('Add', 'Concat', 'Div', 'Mul', 'Neg', 'Sub'):
                pending.extend(node.input)

    # Follow the value path through head layout changes and optional gating.
    for node in graph.node:
        if node.domain or not any(name in context_outputs for name in node.input):
            continue
        if node.output[0] in linears and node.input[0] in context_outputs:
            targets.add(node.output[0])
        elif node.op_type == 'Mul' or (node.op_type in ATTENTION_LAYOUT_OPS and node.input[0] in context_outputs):
            context_outputs.update(node.output)
    return targets


def _qkv_rope_nodes(graph):
    """Find the layout and RoPE paths feeding decomposed attention inputs."""
    producers = {name: node for node in graph.node for name in node.output}
    pending = []
    for context, _, score, _ in _attention_matmuls(graph, producers):
        pending.extend((*score.input, context.input[1]))
    seen, result = set(), set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        node = producers.get(value)
        if node is None or node.domain or node.op_type not in QKV_ROPE_OPS:
            continue
        result.update(node.output)
        pending.extend(node.input)
    return result


def _single_band_targets(graph, weights, tensors):
    targets = set()
    for node in graph.node:
        if not _matches(node, 'MatMul'):
            continue
        weight = weights.get(node.input[1])
        activation = tensors.get(node.input[0])
        if (weight is None or len(weight.dims) != 3 or weight.dims[0] != 1
                or activation is None or len(activation.shape.dim) != 3
                or not re.fullmatch(r'mask_estimators\.\d+\.groups\.\d+\.net\.\d+\.weight', weight.name)):
            continue
        input_features = weight.dims[1]
        blocks = (input_features + QUANTIZATION_BLOCK_SIZE - 1) // QUANTIZATION_BLOCK_SIZE
        # Each INT8 block includes one FP16 scale per output channel.
        if (input_features >= QUANTIZATION_BLOCK_SIZE
                and blocks * (QUANTIZATION_BLOCK_SIZE + 2) < 2 * input_features):
            targets.add(node.output[0])
    return targets


def _quantize_linears(model, targets, unique):
    from onnxruntime.quantization import QuantFormat
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    graph = model.graph
    weights = {weight.name: weight for weight in graph.initializer}
    nodes, selected, expected, squeezed = [], {}, {}, {}
    for node in graph.node:
        bits = targets.get(node.output[0]) if node.output else None
        if bits is None or node.op_type not in ('MatMul', 'Gemm'):
            nodes.append(node)
            continue
        weight = weights[node.input[1]]
        if weight.data_type != TensorProto.FLOAT16:
            raise ValueError(f'Expected FP16 weight for {node.name}')
        product = node.output[0]
        if node.op_type == 'Gemm':
            attrs = _attributes(node)
            if attrs.get('transA', 0) or attrs.get('alpha', 1.0) != 1.0 or attrs.get('beta', 1.0) != 1.0:
                raise ValueError(f'Unsupported Gemm attributes for {node.name}')
            weight_name = weight.name
            if attrs.get('transB', 0):
                weight_name = unique(weight.name + '_transposed')
                graph.initializer.append(numpy_helper.from_array(numpy_helper.to_array(weight).T, weight_name))
            output = product
            bias = node.input[2] if len(node.input) == 3 else ''
            product = unique(output + '_matmul') if bias else output
            nodes.append(helper.make_node('MatMul', [node.input[0], weight_name], [product], name=node.name))
            if bias:
                nodes.append(helper.make_node('Add', [product, bias], [output]))
        else:
            if len(weight.dims) == 3 and weight.dims[0] == 1:
                if weight.name not in squeezed:
                    weight_name = unique(weight.name + '_matrix')
                    data = numpy_helper.to_array(weight)[0]
                    graph.initializer.append(numpy_helper.from_array(data, weight_name))
                    squeezed[weight.name] = weight_name
                node.input[1] = squeezed[weight.name]
            nodes.append(node)
        selected[node.name] = bits
        expected[product] = bits
    if len(selected) != len(targets) or any(not name for name in selected):
        raise ValueError('Weight quantization requires distinct named FP16 projections; check keep filters')
    del graph.node[:]
    graph.node.extend(nodes)
    logger = logging.getLogger(MatMulNBitsQuantizer.__module__)
    level = logger.level
    try:
        logger.setLevel(logging.WARNING)
        for bits in sorted(set(selected.values())):
            quantizer = MatMulNBitsQuantizer(
                model, bits=bits, block_size=QUANTIZATION_BLOCK_SIZE, is_symmetric=True,
                quant_format=QuantFormat.QOperator, op_types_to_quantize=('MatMul',),
                nodes_to_exclude=[node.name for node in nodes
                                  if node.op_type == 'MatMul' and selected.get(node.name) != bits],
            )
            quantizer.process()
            model = quantizer.model.model
    finally:
        logger.setLevel(level)
    quantized = [node for node in model.graph.node
                 if node.domain == 'com.microsoft' and node.op_type == 'MatMulNBits']
    actual = {node.output[0]: _attributes(node).get('bits') for node in quantized}
    if len(quantized) != len(expected) or actual != expected:
        raise ValueError('Unexpected weight quantization coverage or bit width')
    return model


def convert_precision(source, output, *, blocked_ops=(), blocked_nodes=(), fuse_attention=False,
                      quantization='none', ffn_only=False, opset_version=None):
    source, output = os.fspath(source), os.fspath(output)
    if quantization != 'none' and quantization not in QUANTIZATION_BITS:
        raise ValueError(f'Unknown quantization: {quantization}')
    bits = QUANTIZATION_BITS.get(quantization)
    if bits:
        output = quantized_output_path(output, quantization, ffn_only=ffn_only)
    if os.path.realpath(source) == os.path.realpath(output):
        raise ValueError('Use a separate output path')
    model = onnx.load(source)
    opset_version = require_model_opset(model, opset_version, 'Precision conversion input')
    require_onnx_support(opset_version)
    bounded_attention = any(entry.key == BOUNDED_ATTENTION_METADATA and entry.value == '1'
                            for entry in model.metadata_props)
    try_fusion = (fuse_attention or bits) and not bounded_attention and opset_version >= ATTENTION_MIN_OPSET
    if fuse_attention and not try_fusion:
        if bounded_attention:
            print('Skipped Attention fusion to preserve the portable BS-RoFormer graph')
        else:
            print(f'Skipped Attention fusion at opset {opset_version}')
        fuse_attention = False
    if (try_fusion or bits) and any(
            attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
            for node in model.graph.node for attr in node.attribute):
        raise ValueError('Attention fusion and weight quantization require a flat graph')
    model = onnx.shape_inference.infer_shapes(model)
    graph = model.graph
    initializers = {t.name: t for t in graph.initializer}
    tensors = {v.name: v.type.tensor_type for v in (*graph.input, *graph.output, *graph.value_info)}
    types = {name: tensor.elem_type for name, tensor in tensors.items()}
    types.update({t.name: t.data_type for t in graph.initializer})
    ops = FP16_OPS - set(blocked_ops)
    # BS Roformer also uses FP16 Softmax.
    if bounded_attention and 'Softmax' not in blocked_ops:
        ops.add('Softmax')
    blocked = set(blocked_nodes)
    nodes, half, weights = [], {}, []
    generated_casts = set()
    original_nodes = list(graph.node)
    # Keep normalization in FP32. On BS Roformer graphs, propagate FP16 from
    # the QKV projection through its layout and rotary operations.
    used = {name for node in original_nodes for name in (*node.input, *node.output)}
    used.update(types)

    def unique(base):
        name = base
        while name in used:
            name += '_'
        used.add(name)
        return name

    replacements, removed = {}, set()
    if try_fusion and 'Attention' not in blocked_ops:
        replacements, removed = _attention(graph, tensors, types, initializers, blocked_ops, blocked, unique)
    if fuse_attention and not replacements:
        raise ValueError('No eligible attention found; use a safe FP32 export and check keep filters')
    targets = dict.fromkeys(_linear_targets(graph), bits) if bits else {}
    qkv_rope = _qkv_rope_nodes(graph) if bounded_attention else set()
    if bits and not ffn_only:
        extra_targets = (_attention_projection_targets(graph, initializers)
                         | _single_band_targets(graph, initializers, tensors))
        for node in original_nodes:
            if (node.output and node.output[0] in extra_targets
                    and node.op_type in ops and node.name not in blocked):
                targets.setdefault(node.output[0], 8)
    if bits and not targets:
        raise ValueError(f'No eligible projections for {quantization}; use a compatible safe FP32 export')

    def as_half(name):
        if name not in half:
            target = unique(name + '_fp16')
            if name in initializers:
                data = numpy_helper.to_array(initializers[name]).astype(np.float16)
                weights.append(numpy_helper.from_array(data, target))
            else:
                nodes.append(helper.make_node('Cast', [name], [target], to=TensorProto.FLOAT16))
                generated_casts.add(target)
            half[name] = target
        return half[name]

    converted = 0
    quantized_outputs = {}
    for node in original_nodes:
        if node.output and node.output[0] in removed:
            continue
        replacement = replacements.get(node.output[0]) if node.output else None
        crop = None
        if replacement is not None:
            prefix, node, crop = replacement
            nodes.extend(prefix)
        float_inputs = [i for i, name in enumerate(node.input)
                        if name and types.get(name) == TensorProto.FLOAT]
        # Propagate FP16 across layout operators while preserving FP32 consumers.
        if (node.domain in ('', 'ai.onnx') and node.op_type in FP16_LAYOUT_OPS
                and node.op_type not in blocked_ops and node.name not in blocked
                and float_inputs and len(node.output) == 1
                and types.get(node.output[0]) == TensorProto.FLOAT
                and all(node.input[i] in half for i in float_inputs)):
            out = node.output[0]
            for i in float_inputs:
                node.input[i] = half[node.input[i]]
            target = unique(out + '_fp16')
            node.output[0] = target
            nodes.append(node)
            half[out] = target
            nodes.append(helper.make_node('Cast', [target], [out], to=TensorProto.FLOAT))
            generated_casts.add(out)
            continue
        if (any(out in qkv_rope for out in node.output) and node.op_type not in blocked_ops
                and node.name not in blocked
                and any(name in half for name in node.input)
                and all(types.get(name) == TensorProto.FLOAT for name in node.output if name)):
            for i, name in enumerate(node.input):
                if name and types.get(name) == TensorProto.FLOAT:
                    node.input[i] = as_half(name)
            outputs = list(node.output)
            for i, out in enumerate(outputs):
                if out:
                    node.output[i] = unique(out + '_fp16')
            nodes.append(node)
            for out, target in zip(outputs, node.output):
                if out:
                    half[out] = target
                    nodes.append(helper.make_node('Cast', [target], [out], to=TensorProto.FLOAT))
                    generated_casts.add(out)
            converted += 1
            continue
        bias_add = (node.op_type == 'Add' and 'Add' not in blocked_ops
                    and any(name in half for name in node.input)
                    and any(name in initializers for name in node.input))
        if (node.domain not in ('', 'ai.onnx') or (node.op_type not in ops and not bias_add and replacement is None)
                or node.name in blocked or len(node.output) != 1
                or types.get(node.output[0]) != TensorProto.FLOAT
                or any(types.get(name) != TensorProto.FLOAT for name in node.input if name)):
            nodes.append(node)
            continue
        out = node.output[0]
        for i, name in enumerate(node.input):
            if name:
                node.input[i] = as_half(name)
        target = unique(out + '_fp16')
        node.output[0] = target
        nodes.append(node)
        if crop is not None:
            crop.input[0] = target
            out = crop.output[0]
            target = unique(out + '_fp16')
            crop.output[0] = target
            nodes.append(crop)
        if out in targets:
            quantized_outputs[target] = targets[out]
        half[out] = target
        nodes.append(helper.make_node('Cast', [target], [out], to=TensorProto.FLOAT))
        generated_casts.add(out)
        converted += 1

    # Drop unused FP32 casts and weights while retaining graph outputs.
    live = {v.name for v in (*graph.input, *graph.output)}
    retained = []
    for node in reversed(nodes):
        if not (node.op_type == 'Cast' and node.output[0] in generated_casts) or any(name in live for name in node.output):
            retained.append(node)
            live.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(retained))
    kept_weights = [t for t in (*initializers.values(), *weights) if t.name in live]
    del graph.initializer[:]
    graph.initializer.extend(kept_weights)
    # Rebuild inferred types for renamed values.
    del graph.value_info[:]
    if bits:
        if len(quantized_outputs) != len(targets):
            raise ValueError(f'{quantization} requires the selected FP16 projections; check keep filters')
        model = _quantize_linears(model, quantized_outputs, unique)
    require_model_opset(model, opset_version, 'Precision conversion output')
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model, full_check=bool(bits))
    output_dir = os.path.dirname(output) or '.'
    os.makedirs(output_dir, exist_ok=True)
    if bits:
        with temporary_directory(output_dir) as tmp:
            staged = os.path.join(tmp, 'quantized.onnx')
            onnx.save(model, staged)
            os.replace(staged, output)
        counts = Counter(targets.values())
        summary = ', '.join(f'{count} INT{width}' for width, count in sorted(counts.items()))
        print(f'{quantization}: quantized {summary} projections (block size {QUANTIZATION_BLOCK_SIZE})')
    else:
        onnx.save(model, output)
    print(f'Mixed precision graph: {output}; {converted} FP16 compute nodes')
    if replacements:
        print(f'Fused {len(replacements)} FP16 Attention nodes')
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True, help='Output path with a suffix applied when quantizing')
    p.add_argument('--opset_version', type=int)
    p.add_argument('--keep_op', action='append', default=[])
    p.add_argument('--keep_node', action='append', default=[])
    p.add_argument('--fuse_attention', action='store_true',
                   help='Fuse attention for CUDA on opset 23 or later')
    p.add_argument('--quantization', choices=('none', *QUANTIZATION_BITS), default='none',
                   help='Quantize eligible feed-forward, attention and single-band mask projection weights')
    p.add_argument('--ffn_only', action='store_true', help='Quantize only feed-forward weights')
    args = p.parse_args()
    convert_precision(args.input, args.output, blocked_ops=args.keep_op, blocked_nodes=args.keep_node,
                      fuse_attention=args.fuse_attention, quantization=args.quantization,
                      ffn_only=args.ffn_only, opset_version=args.opset_version)


if __name__ == '__main__':
    main()
