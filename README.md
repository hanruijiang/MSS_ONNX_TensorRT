# MSS ONNX — Music source separation

Music source separation with ONNX Runtime on CPU, CUDA or Native WebGPU. ONNX Runtime runs the spectral core. PyTorch handles STFT, mask application and iSTFT.

## Models

| Model | `--model_type` | Configuration | Pretrained checkpoint |
|---|---|---|---|
| MDX23C | `mdx23c` | [YAML](configs/config_vocals_mdx23c.yaml) | [Download](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.0/model_vocals_mdx23c_sdr_10.17.ckpt) |
| BS Roformer (viperx) | `bs_roformer` | [YAML](configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml) | [Download](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt) |
| BS-RoFormer SW Fixed (6 stems) | `bs_roformer` | [YAML](configs/bs_roformer_sw.yaml) | [Download](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt) |
| SCNet-Roformer (4 stems) | `scnet_roformer` | [YAML](configs/scnet_roformer_moises.yaml) | [Download](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.24/scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt) |

## Installation

Use Python 3.10+ and install PyTorch for your CPU or CUDA platform.

```bash
pip install -r requirements-onnx.txt  # CPU ONNX Runtime
# CUDA ONNX Runtime:
pip install -r requirements.txt onnxruntime-gpu
# For checkpoint-to-ONNX export:
pip install -r requirements-export.txt
# Native WebGPU:
pip install -r requirements-onnx.txt onnxruntime-ep-webgpu
# Export tools with CUDA ORT:
pip install -r requirements.txt "torch>=2.10" "onnx>=1.18" onnxscript onnxruntime-gpu
```

BS Roformer export also requires `pip install rotary-embedding-torch==0.3.5`.

## Inference

```bash
python inference.py --model_type bs_roformer \
  --config_path configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml \
  --input_folder input --store_dir outputs --extract_instrumental \
  --onnx_model_path weights/bs_roformer.onnx --force_cpu
```

Select `--provider cpu`, `cuda` or `webgpu`. The default `auto` selects CUDA when available, otherwise CPU.

## ONNX export

```bash
python export_to_onnx.py --model_type bs_roformer \
  --config_path configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml \
  --checkpoint_path weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt \
  --output_path weights/bs_roformer.onnx --optimization safe --force_cpu
```

Export uses opset 23 by default. Set `--opset_version` to choose another opset.
SCNet-Roformer requires `--shape_mode static`.

See the [inference guide](docs/inference.md) for chunk and batch settings, precision, audio output and tensor shapes.

## Native WebGPU optimization

See the [Native WebGPU guide](docs/native_webgpu.md) for optimization, graph capture and benchmarking.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Credits

MSST by [ZFTurbo](https://github.com/ZFTurbo/Music-Source-Separation-Training). See [LICENSE](LICENSE) for license terms.
