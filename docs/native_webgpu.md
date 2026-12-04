# Native WebGPU

PyTorch FP32 STFT → ONNX spectral core → FP32 mask application / iSTFT.

## Export and optimization

Install the WebGPU and export dependencies listed in the [README](../README.md#installation).

```sh
python export_to_onnx.py --model_type bs_roformer \
  --config_path configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml \
  --checkpoint_path weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt \
  --output_path weights/bs_safe_fp32.onnx --optimization safe --group_size 4 \
  --shape_mode static --batch_size 1 --force_cpu

python optimize_onnx.py --input weights/bs_safe_fp32.onnx --output weights/bs_optimized_fp32.onnx
python convert_onnx_precision.py --input weights/bs_optimized_fp32.onnx --output weights/bs_optimized_fp16.onnx
```

- `--optimization safe` packs BS Roformer bands and mask estimators, merges QKV and gate projections, and precomputes fixed RoPE tables.
- `--group_size` sets the maximum packed group size. It defaults to 4 and is capped at 8.
- `--shape_mode static` sets fixed graph dimensions for capture. Dynamic export supports batch for MDX23C and BS Roformer, and time for BS Roformer.
- `--chunk_size` and `--batch_size` set the export dimensions. MDX23C chunk sizes must match the encoder and decoder strides.

`optimize_onnx.py` applies ORT BASIC and ONNX shape inference.

Mixed precision converts Conv, ConvTranspose, MatMul, Gemm, bias additions and
selected activation kernels to FP16. For BS RoFormer, softmax also runs in
FP16. Graph I/O, normalization and position tables remain FP32. Use `--keep_op`
or `--keep_node` to keep selected compute kernels in FP32.

See the [precision guide](inference.md#precision-conversion-and-weight-quantization) for weight quantization options.

## Inference

```sh
python inference.py --model_type bs_roformer \
  --config_path configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml \
  --input_folder input --store_dir output --onnx_model_path weights/bs_optimized_fp16.onnx \
  --provider webgpu --webgpu_layout NCHW
```

Set `--chunk_size` to match a static export. Use `--webgpu_graph_capture` for
static graphs that can run on WebGPU.

| Option | Values |
|---|---|
| `--webgpu_layout` | NCHW, NHWC |
| `--webgpu_buffer_cache` | bucket (default), simple, lazyRelease, disabled |
| `--webgpu_graph_capture` | Capture and replay fixed-shape inference |
| `--webgpu_strict` | Disable CPU EP fallback |

## Benchmark

```sh
python benchmark_webgpu.py --model_type bs_roformer \
  --config_path configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml \
  --reference weights/bs_safe_fp32.onnx --model weights/bs_optimized_fp16.onnx \
  --provider webgpu --graph_capture --batch_size 1
```

The benchmark reports warm p50/p95 core latency including GPU transfers, and compares spectral and waveform outputs against the reference graph. `--profile` saves an ORT profile.

[Native WebGPU EP](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html)
