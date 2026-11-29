"""Shared filesystem helpers for ONNX tools."""
from contextlib import contextmanager
import os
import shutil
from uuid import uuid4


@contextmanager
def temporary_directory(parent):
    directory = os.path.join(parent, f'tmp{uuid4().hex}')
    os.mkdir(directory, mode=0o700)
    try:
        yield directory
    finally:
        shutil.rmtree(directory)
