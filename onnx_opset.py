"""Target opset validation for ONNX model generation."""

DEFAULT_ONNX_OPSET_VERSION = 23


def require_onnx_support(opset_version):
    import onnx

    supported = onnx.defs.onnx_opset_version()
    if not 1 <= opset_version <= supported:
        raise ValueError(f'ONNX opset {opset_version} is outside the installed range 1..{supported}')


def require_opset(version, target, stage):
    if version != target:
        raise ValueError(f'{stage} requires ai.onnx opset {target} (got {version})')


def require_model_opset(model, target, stage):
    version = next((entry.version for entry in model.opset_import if entry.domain in ('', 'ai.onnx')), None)
    if version is None:
        raise ValueError(f'{stage} does not declare an ai.onnx opset')
    if target is not None:
        require_opset(version, target, stage)
    return version
