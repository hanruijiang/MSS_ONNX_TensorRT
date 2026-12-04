"""Split BS Roformer time attention after PyTorch's ONNX optimization."""
from collections import Counter
import re

from onnx import TensorProto, helper


def bound_time_attention(model, bands, expected, group_size=2):
    graph = model.graph
    producers = {out: node for node in graph.node for out in node.output}
    uses = Counter(value for node in graph.node for value in node.input)
    uses.update(value.name for value in graph.output)
    # Module paths distinguish time (axis 0) from frequency (axis 1).
    scope_pattern = re.compile(r'layers\.\d+\.0\.layers\.\d+\.0\.attend(?:[.\'\"]|$)')

    def time_scope(node):
        return any(prop.key == 'pkg.torch.onnx.name_scopes' and scope_pattern.search(prop.value)
                   for prop in node.metadata_props)

    matches = []
    for context in graph.node:
        if context.domain or context.op_type != 'MatMul':
            continue
        softmax = producers.get(context.input[0])
        if softmax is None or softmax.domain or softmax.op_type != 'Softmax':
            continue
        score = producers.get(softmax.input[0])
        if score is None or score.domain or score.op_type != 'MatMul':
            continue
        if not any(time_scope(node) for node in (score, softmax, context)):
            continue
        axis = next((helper.get_attribute_value(a) for a in softmax.attribute if a.name == 'axis'), -1)
        if axis not in (-1, 3) or uses[score.output[0]] != 1 or uses[softmax.output[0]] != 1:
            raise ValueError('Cannot safely split BS Roformer time attention')
        matches.append((score, softmax, context))
    if len(matches) != expected:
        raise ValueError(f'Expected {expected} BS Roformer time attention nodes, found {len(matches)}; '
                         'the exporter may have changed its graph or scope metadata')

    used = {name for node in graph.node for name in (*node.input, *node.output)}
    used.update(t.name for t in graph.initializer)
    used.update(v.name for v in (*graph.input, *graph.output, *graph.value_info))

    def unique(base):
        name = base
        while name in used:
            name += '_'
        used.add(name)
        return name

    def constant(values):
        name = unique('bounded_attention_const')
        graph.initializer.append(helper.make_tensor(name, TensorProto.INT64, [len(values)], values))
        return name

    prefix = constant([-1, bands])
    flat_prefix = constant([-1])
    tail_start, tail_end, axis_zero = constant([1]), constant([4]), constant([0])
    axis_band = constant([1])
    replacements, removed = {}, set()
    for score, softmax, context in matches:
        nodes = []

        def op(kind, inputs, **attrs):
            output = unique('bounded_attention_' + kind.lower())
            nodes.append(helper.make_node(kind, inputs, [output], name=unique('bounded_' + kind), **attrs))
            return output

        grouped, tails = [], []
        for value in (score.input[0], score.input[1], context.input[1]):
            shape = op('Shape', [value])
            tail = op('Slice', [shape, tail_start, tail_end, axis_zero])
            expanded_shape = op('Concat', [prefix, tail], axis=0)
            grouped.append(op('Reshape', [value, expanded_shape]))
            tails.append(tail)
        parts = []
        for start in range(0, bands, group_size):
            stop = min(start + group_size, bands)
            begin, end = constant([start]), constant([stop])
            inputs = []
            for value, tail in zip(grouped, tails):
                piece = op('Slice', [value, begin, end, axis_band])
                flat_shape = op('Concat', [flat_prefix, tail], axis=0)
                inputs.append(op('Reshape', [piece, flat_shape]))
            logits = op('MatMul', inputs[:2])
            probabilities = op('Softmax', [logits], axis=axis)
            result = op('MatMul', [probabilities, inputs[2]])
            result_shape = op('Concat', [constant([-1, stop - start]), tails[2]], axis=0)
            parts.append(op('Reshape', [result, result_shape]))
        while len(parts) > 8:
            parts = [op('Concat', parts[i:i + 8], axis=1) for i in range(0, len(parts), 8)]
        joined = op('Concat', parts, axis=1) if len(parts) > 1 else parts[0]
        output_shape = op('Shape', [context.input[1]])
        nodes.append(helper.make_node('Reshape', [joined, output_shape], list(context.output),
                                      name=unique('bounded_attention_output')))
        replacements[context.output[0]] = nodes
        removed.update((score.output[0], softmax.output[0]))

    nodes = []
    for node in graph.node:
        if node.output and node.output[0] in replacements:
            nodes.extend(replacements[node.output[0]])
        elif not node.output or node.output[0] not in removed:
            nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    return len(matches)
