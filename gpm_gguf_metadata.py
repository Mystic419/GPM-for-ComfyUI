"""Read small GGUF metadata fields without loading model tensors or new dependencies."""
from __future__ import annotations

import functools
import struct
from pathlib import Path

_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_KEYS = {"general.architecture", "general.type", "general.name", "clip.projector_type",
         "clip.vision.projection_dim", "qwen3vl.embedding_length", "qwen35.embedding_length"}


def read_metadata(path: Path) -> dict:
    try:
        path = Path(path).resolve()
        stat = path.stat()
        return dict(_read_cached(str(path), stat.st_size, stat.st_mtime_ns))
    except (OSError, ValueError, EOFError, UnicodeError, struct.error):
        return {}


@functools.lru_cache(maxsize=256)
def _read_cached(path: str, file_size: int, mtime_ns: int) -> tuple:
    del mtime_ns
    with open(path, "rb") as file:
        def read(n):
            data = file.read(n)
            if len(data) != n:
                raise EOFError("truncated GGUF")
            return data

        def u32(): return struct.unpack("<I", read(4))[0]
        def u64(): return struct.unpack("<Q", read(8))[0]
        def skip_bytes(n):
            if n < 0 or n > file_size - file.tell():
                raise ValueError("invalid GGUF length")
            file.seek(n, 1)
        def string():
            n = u64()
            if n > 1024 * 1024:
                raise ValueError("GGUF string too long")
            return read(n).decode("utf-8")
        def skip(value_type, depth=0):
            if depth > 2:
                raise ValueError("nested GGUF arrays")
            if value_type in _SIZES:
                skip_bytes(_SIZES[value_type])
            elif value_type == 8:
                skip_bytes(u64())
            elif value_type == 9:
                inner, count = u32(), u64()
                if inner in _SIZES:
                    skip_bytes(count * _SIZES[inner])
                else:
                    if count > 1_000_000:
                        raise ValueError("GGUF array too large")
                    for _ in range(count): skip(inner, depth + 1)
            else:
                raise ValueError("unknown GGUF value type")

        if read(4) != b"GGUF" or u32() not in (2, 3):
            raise ValueError("invalid GGUF header")
        u64()  # tensor count
        count = u64()
        if count > 100_000:
            raise ValueError("too many GGUF metadata fields")
        values = {}
        for _ in range(count):
            key, kind = string(), u32()
            # Large tokenizer arrays are not needed for model identification.
            if key.startswith("tokenizer."):
                break
            if key in _KEYS and kind == 8:
                values[key] = string()
            elif key in _KEYS and kind == 4:
                values[key] = u32()
            else:
                skip(kind)
        return tuple(values.items())
