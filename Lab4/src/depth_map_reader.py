"""Чтение карт глубины формата Height, Width, затем double построчно."""
from __future__ import annotations

import struct
import math
from pathlib import Path

import numpy as np


def read_depth_map(path: str | Path, header_format: str = "<ii", byte_order: str = "little") -> np.ndarray:
    """Read a depth map. header_format is a struct format yielding (height, width).

    The handout specifies the field order and double payload, but not the
    integer representation/endianness. Those therefore remain configurable.
    """
    path = Path(path)
    try:
        header = struct.Struct(header_format)
    except struct.error as exc:
        raise ValueError(f"Некорректный header_format {header_format!r}: {exc}") from exc
    if header.size <= 0:
        raise ValueError("Заголовок карты глубины не может быть пустым")
    data = path.read_bytes()
    if len(data) < header.size:
        raise ValueError(f"Файл короче заголовка ({len(data)} < {header.size} байт)")
    try:
        dimensions = header.unpack_from(data)
    except struct.error as exc:
        raise ValueError(f"Не удалось прочитать Height и Width: {exc}") from exc
    if len(dimensions) != 2:
        raise ValueError("Заголовок должен содержать ровно два поля: Height и Width")
    height_value, width_value = dimensions
    if (not math.isfinite(height_value) or not math.isfinite(width_value)
            or height_value <= 0 or width_value <= 0
            or not float(height_value).is_integer() or not float(width_value).is_integer()):
        raise ValueError(f"Размеры карты должны быть положительными целыми: Height={height_value}, Width={width_value}")
    height, width = int(height_value), int(width_value)
    if height <= 0 or width <= 0:
        raise ValueError(f"Размеры карты должны быть положительными: Height={height}, Width={width}")
    if height * width > 100_000_000:
        raise ValueError(f"Слишком большая карта: {height} x {width}")
    expected = header.size + height * width * 8
    if len(data) != expected:
        raise ValueError(f"Размер файла не совпадает с заголовком: ожидалось {expected} байт, получено {len(data)}")
    if byte_order not in ("little", "big"):
        raise ValueError("byte_order должен иметь значение 'little' или 'big'")
    depth = np.frombuffer(data, dtype=np.dtype("<f8" if byte_order == "little" else ">f8"),
                          offset=header.size).astype(np.float64).reshape(height, width)
    if not np.isfinite(depth).all():
        raise ValueError("Карта содержит NaN или бесконечные глубины")
    if np.any(depth < 0):
        raise ValueError("Карта содержит отрицательные глубины")
    return depth
