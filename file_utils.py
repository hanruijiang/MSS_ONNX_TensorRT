"""Shared filesystem helpers for ONNX tools."""
from contextlib import contextmanager
import os
import re
import shutil
from uuid import uuid4


def quantized_output_path(path, quantization, *, ffn_only=False):
    """Apply the requested quantization suffix to an ONNX output path."""
    stem, extension = os.path.splitext(os.fspath(path))
    stem = re.sub(r'_(?:ffn_)?int[48]$', '', stem)
    suffix = f'ffn_{quantization}' if ffn_only else quantization
    return f'{stem}_{suffix}{extension}'


@contextmanager
def temporary_directory(parent):
    directory = os.path.join(parent, f'tmp{uuid4().hex}')
    os.mkdir(directory, mode=0o700)
    try:
        yield directory
    finally:
        shutil.rmtree(directory)
