"""Read and validate little-endian binary depth maps."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


_HEADER_FORMAT = "<dd"
_HEADER_SIZE = struct.calcsize(_HEADER_FORMAT)
_DEPTH_DTYPE = np.dtype("<f8")


class DepthMapError(Exception):
    """Base class for errors encountered while reading a depth map."""


class DepthMapFormatError(DepthMapError):
    """Raised when a depth map does not match the documented binary format."""


def read_depth_map(file_path: str | Path) -> NDArray[np.float64]:
    """Read a depth map and return its values in ``(height, width)`` order.

    The file consists of little-endian double precision height and width
    values followed by ``height * width`` little-endian double precision
    samples stored row by row. Zero samples are preserved.

    Args:
        file_path: Path to the binary ``.dat`` file.

    Returns:
        A writable NumPy array with dtype ``float64`` and shape
        ``(height, width)``.

    Raises:
        FileNotFoundError: If the requested file does not exist.
        DepthMapError: If the file cannot be read.
        DepthMapFormatError: If the header, dimensions, data length, or
            depth values are invalid.
    """
    path = Path(file_path)

    try:
        with path.open("rb") as data_file:
            header = data_file.read(_HEADER_SIZE)
            if len(header) != _HEADER_SIZE:
                raise DepthMapFormatError(
                    f"Некорректный заголовок {path}: ожидалось {_HEADER_SIZE} байт, "
                    f"получено {len(header)}."
                )

            height_value, width_value = struct.unpack(_HEADER_FORMAT, header)
            height = _validate_dimension(height_value, "Height", path)
            width = _validate_dimension(width_value, "Width", path)
            expected_size = _HEADER_SIZE + height * width * _DEPTH_DTYPE.itemsize

            actual_size = path.stat().st_size
            if actual_size != expected_size:
                expected_values = height * width
                payload_size = max(actual_size - _HEADER_SIZE, 0)
                raise DepthMapFormatError(
                    f"Некорректный размер файла {path}: ожидалось {expected_size} байт "
                    f"({expected_values} значений), получено {actual_size} байт "
                    f"(данные: {payload_size} байт)."
                )

            depth_values = np.fromfile(data_file, dtype=_DEPTH_DTYPE, count=height * width)
    except FileNotFoundError:
        raise
    except DepthMapError:
        raise
    except OSError as error:
        raise DepthMapError(f"Не удалось прочитать файл {path}: {error}") from error

    if depth_values.size != height * width:
        raise DepthMapFormatError(
            f"Файл {path} был изменён во время чтения: ожидалось {height * width} "
            f"значений, прочитано {depth_values.size}."
        )

    finite_mask = np.isfinite(depth_values)
    if not finite_mask.all():
        invalid_index = int(np.flatnonzero(~finite_mask)[0])
        row, column = divmod(invalid_index, width)
        invalid_value = depth_values[invalid_index]
        raise DepthMapFormatError(
            f"Файл {path} содержит NaN или Inf по индексу ({row}, {column}). "
            f"Значение: {invalid_value}."
        )

    return depth_values.reshape((height, width))


def _validate_dimension(value: float, field_name: str, path: Path) -> int:
    """Validate a header dimension and convert it to an integer."""
    if not math.isfinite(value) or value <= 0 or not value.is_integer():
        raise DepthMapFormatError(
            f"Некорректное значение {field_name} в заголовке {path}: {value!r}; "
            "ожидалось положительное целое число."
        )
    return int(value)
