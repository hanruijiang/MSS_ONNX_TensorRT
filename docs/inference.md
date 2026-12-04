# ONNX Runtime and model contracts

The presets process 44.1 kHz stereo and duplicate mono input across both channels. MDX23C and viperx output vocals. SW Fixed outputs six stems and SCNet-Roformer outputs four. `--extract_instrumental` writes mixture minus vocals. WAV uses floating point and FLAC uses PCM_16 or PCM_24.

| Model | Core input | Core output |
|---|---|---|
| MDX23C | B × 4 × F × T | B × 4 × F × T vocal spectrum |
| BS Roformer | B × T × (F × 4) | B × stems × (F × 2) × T × 2 complex masks |
| SCNet-Roformer | B × 4 × F × T | B × stems × 4 × F × T complex mask planes |

BS Roformer zeroes the DC bin by default. Set `model.zero_dc: false` to retain it.

## Runtime selection

- `--onnx_model_path` selects an exported spectral core.
- `--provider` accepts `auto`, `cpu`, `cuda`, or `webgpu`. See the [Native WebGPU guide](native_webgpu.md).
- `--device_id` selects a CUDA device. `--force_cpu` selects CPU.
- `--use_tta` averages predictions from the input, swapped channels and inverted polarity.
- `--chunk_size` and `--batch_size` override inference settings. Use the export chunk size for static graphs. Inference uses the graph's fixed batch size when present and pads the final batch.

CPU, CUDA and Native WebGPU use FP32 graph inputs and outputs.

## Memory and precision

For BS Roformer, `--chunk_size 131072 --batch_size 1` reduces memory use. Apply the same settings at export for a static graph.

### Precision conversion and weight quantization

`convert_onnx_precision.py` preserves the input opset. `--fuse_attention` converts eligible opset 23+ patterns to ONNX Attention with FP32 softmax. BS Roformer exports retain grouped attention.

For BS Roformer exports, mixed-precision conversion uses FP16 for QKV layout,
rotary-position calculations and Softmax. Normalization remains FP32. FP16
values can also pass through `Reshape` and `Transpose` without conversion.

Pass `--quantization int8` or `--quantization int4` to `export_to_onnx.py` with
`--optimization safe`, or to `convert_onnx_precision.py` with an optimized FP32
ONNX input. The converter uses symmetric blocks of 64 and ONNX Runtime's
`com.microsoft::MatMulNBits`. Graph inputs and outputs stay FP32.

| Mode | Feed-forward weights | Attention and single-band mask projections by default |
| --- | --- | --- |
| `int8` | INT8 | INT8 |
| `int4` | INT4 | INT8 |

Use `--ffn_only` to limit weight quantization to feed-forward layers. With
`--output model.onnx` and `--quantization int4`, the converter writes
`model_int4.onnx`. Adding `--ffn_only` writes `model_ffn_int4.onnx`. The exporter
applies the same suffix rules to `--output_path`.

Feed-forward weights include Roformer FFNs and MDX23C TDF layers. Quantization also fuses eligible attention patterns. Use `--keep_op Attention` to retain decomposed attention.

## Configuration

`audio` defines the sample rate and convolutional-model STFT settings. `model` defines the neural network and Roformer STFT settings. `inference` defines `chunk_size`, `batch_size` and `num_overlap`. Set `inference.normalize` to enable waveform normalization.

## Sources

- [MSST checkpoint releases](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases)
