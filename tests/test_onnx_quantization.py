import os
import shutil
import unittest
import uuid
from contextlib import contextmanager

import numpy as np

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError:
    onnx = None


@contextmanager
def temporary_directory():
    path = os.path.join(os.getcwd(), f'test_quantization_{uuid.uuid4().hex}')
    os.mkdir(path)
    try:
        yield path
    finally:
        shutil.rmtree(path)


@unittest.skipIf(onnx is None, 'ONNX export dependencies are optional')
class ONNXQuantizationTests(unittest.TestCase):
    def _write_source(self, path, opset=23, bias_queries=1):
        band_weight = 'mask_estimators.0.groups.0.net.0.weight'
        grouped_weight = 'mask_estimators.0.groups.1.net.0.weight'
        padded_weight = 'mask_estimators.0.groups.2.net.0.weight'
        matrix = np.eye(64, dtype=np.float32)
        initializers = {
            'qkv_weight': np.tile(matrix, (1, 3)),
            'out_weight': matrix,
            'other_weight': matrix,
            'ffn_up_weight': matrix,
            'ffn_down_weight': matrix,
            'ffn_bias': np.full(64, 0.05, dtype=np.float32),
            band_weight: matrix[None],
            grouped_weight: np.stack([matrix, matrix]),
            padded_weight: np.pad(matrix[None], ((0, 0), (0, 1), (0, 0))),
            'padded_feature': np.zeros((1, 3, 1), dtype=np.float32),
            'position_bias': np.zeros((1, 1, bias_queries, 3), dtype=np.float32),
            'head_axis': np.array([1], dtype=np.int64),
            'batch_axis': np.array([0], dtype=np.int64),
            'flat_shape': np.array([3, 64], dtype=np.int64),
            'batched_shape': np.array([1, 3, 64], dtype=np.int64),
        }
        node = helper.make_node
        nodes = [
            node('MatMul', ['input', 'qkv_weight'], ['qkv'], name='qkv'),
            node('Split', ['qkv'], ['q', 'k', 'v'], axis=-1, num_outputs=3),
            node('Unsqueeze', ['q', 'head_axis'], ['query']),
            node('Unsqueeze', ['k', 'head_axis'], ['key']),
            node('Unsqueeze', ['v', 'head_axis'], ['value']),
            node('Transpose', ['key'], ['transposed_key'], perm=[0, 1, 3, 2]),
            node('MatMul', ['query', 'transposed_key'], ['scores']),
            node('Add', ['scores', 'position_bias'], ['logits']),
            node('Softmax', ['logits'], ['probability'], axis=-1),
            node('MatMul', ['probability', 'value'], ['context']),
            node('Squeeze', ['context', 'head_axis'], ['merged']),
            node('MatMul', ['merged', 'out_weight'], ['projected'], name='out'),
            node('MatMul', ['projected', 'other_weight'], ['other'], name='other'),
            node('Reshape', ['other', 'flat_shape'], ['ffn_input']),
            node('Gemm', ['ffn_input', 'ffn_up_weight', 'ffn_bias'], ['ffn_expanded'], name='ffn_up'),
            node('Reshape', ['ffn_expanded', 'batched_shape'], ['activation_input']),
            node('Gelu', ['activation_input'], ['activation']),
            node('Reshape', ['activation', 'flat_shape'], ['down_input']),
            node('Gemm', ['down_input', 'ffn_down_weight', 'ffn_bias'], ['ffn_reduced'], name='ffn_down'),
            node('Reshape', ['ffn_reduced', 'batched_shape'], ['ffn']),
            node('MatMul', ['ffn', band_weight], ['band'], name='band'),
            node('MatMul', ['ffn', grouped_weight], ['grouped'], name='grouped'),
            node('Concat', ['ffn', 'padded_feature'], ['padded_activation'], axis=-1),
            node('MatMul', ['padded_activation', padded_weight], ['padded_band'], name='padded_band'),
            node('Squeeze', ['ffn', 'batch_axis'], ['rank_two']),
            node('MatMul', ['rank_two', band_weight], ['rank_two_band'], name='rank_two_band'),
        ]
        outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [batch, 3, 64])
                   for name, batch in [('band', 1), ('grouped', 2), ('padded_band', 1), ('rank_two_band', 1)]]
        graph = helper.make_graph(nodes, 'spectral_core',
                                  [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 64])],
                                  outputs, [numpy_helper.from_array(array, name)
                                            for name, array in initializers.items()])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)], ir_version=10)
        onnx.save(model, path)

    def _check_projections(self, output, ffn_bits, *, ffn_only=False):
        nodes = onnx.load(output).graph.node
        quantized = {n.name.rsplit('_Q', 1)[0]: next(a.i for a in n.attribute if a.name == 'bits')
                     for n in nodes if n.op_type == 'MatMulNBits' and n.domain == 'com.microsoft'}
        expected = {'ffn_up': ffn_bits, 'ffn_down': ffn_bits}
        if not ffn_only:
            expected.update(qkv=8, out=8, band=8)
        self.assertEqual(quantized, expected)
        return nodes

    def test_quantization_modes(self):
        import onnxruntime as ort
        from convert_onnx_precision import convert_precision

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        values = {'input': np.random.default_rng(0).uniform(-0.25, 0.25, (1, 3, 64)).astype(np.float32)}
        with temporary_directory() as tmp:
            source, output_base = os.path.join(tmp, 'source.onnx'), os.path.join(tmp, 'quantized.onnx')
            self._write_source(source)
            expected = ort.InferenceSession(str(source), options, providers=['CPUExecutionProvider']).run(None, values)
            for bits, ffn_only in ((4, False), (8, False), (4, True), (8, True)):
                with self.subTest(bits=bits, ffn_only=ffn_only):
                    output = convert_precision(source, output_base, quantization=f'int{bits}', ffn_only=ffn_only)
                    suffix = f'ffn_int{bits}' if ffn_only else f'int{bits}'
                    self.assertEqual(os.path.basename(output), f'quantized_{suffix}.onnx')
                    self._check_projections(output, bits, ffn_only=ffn_only)
                    session = ort.InferenceSession(str(output), options, providers=['CPUExecutionProvider'])
                    for actual, reference in zip(session.run(None, values), expected):
                        self.assertEqual(actual.shape, reference.shape)
                        self.assertEqual(actual.dtype, np.float32)
                        np.testing.assert_allclose(actual, reference, atol=1e-3)

    def test_attention_projection_selection_with_fusion(self):
        from convert_onnx_precision import convert_precision

        with temporary_directory() as tmp:
            source, output_base = os.path.join(tmp, 'source.onnx'), os.path.join(tmp, 'quantized.onnx')
            for opset, expected_fusions in ((21, 0), (23, 1)):
                with self.subTest(opset=opset):
                    self._write_source(source, opset=opset, bias_queries=3)
                    output = convert_precision(source, output_base, quantization='int4', opset_version=opset)
                    nodes = self._check_projections(output, 4)
                    self.assertEqual(sum(n.op_type == 'Attention' and not n.domain for n in nodes),
                                     expected_fusions)
                    self.assertEqual(onnx.load(output).opset_import[0].version, opset)


if __name__ == '__main__':
    unittest.main()
