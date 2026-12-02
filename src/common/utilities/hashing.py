"""SHA-256 hashing utilities for datasets, splits, and checkpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Union

CHUNK_SIZE = 1024 * 1024  # 1 MiB


def compute_sha256(path: Union[str, Path]) -> str:
    """Compute hex-encoded SHA-256 digest of a file using streaming reads."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot compute SHA-256; file not found: {file_path}")
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()
