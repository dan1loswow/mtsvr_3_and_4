"""Tests for reading and validating binary depth maps."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from src.depthmap_converter.core.depth_reader import (
    DepthMapFormatError,
    read_depth_map,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data"


def _write_map(path: Path, height: float, width: float, values: list[float]) -> None:
    """Write a small test map using the documented binary layout."""
    with path.open("wb") as output_file:
        output_file.write(struct.pack("<dd", height, width))
        output_file.write(np.asarray(values, dtype="<f8").tobytes())


def test_reads_test_depth_map_with_expected_shape_and_zero_count() -> None:
    """Read the supplied test map and verify its documented statistics."""
    depth_map = read_depth_map(DATA_DIRECTORY / "DepthMap_Test.dat")

    assert depth_map.shape == (480, 640)
    assert depth_map.dtype == np.float64
    assert np.count_nonzero(depth_map == 0) == 226_708
    assert np.count_nonzero(depth_map != 0) == 80_492
    assert float(depth_map[depth_map != 0].min()) == pytest.approx(188.6077)
    assert float(depth_map.max()) == pytest.approx(300.0381)


def test_reads_main_depth_map_with_expected_shape_and_zero_count() -> None:
    """Read the supplied variant 12 map and verify its documented statistics."""
    depth_map = read_depth_map(DATA_DIRECTORY / "DepthMap_12.dat")

    assert depth_map.shape == (480, 640)
    assert depth_map.dtype == np.float64
    assert np.count_nonzero(depth_map == 0) == 267_753
    assert np.count_nonzero(depth_map != 0) == 39_447
    assert float(depth_map[depth_map != 0].min()) == pytest.approx(258.7657)
    assert float(depth_map.max()) == pytest.approx(322.7535)


def test_preserves_zero_values_and_row_major_shape(tmp_path: Path) -> None:
    """Keep zeros and map sequential input samples to rows in order."""
    path = tmp_path / "small.dat"
    _write_map(path, 2, 3, [0.0, 1.0, 2.0, 3.0, 0.0, 5.0])

    result = read_depth_map(path)

    np.testing.assert_array_equal(result, [[0, 1, 2], [3, 0, 5]])
    assert result.flags.writeable


def test_missing_file_raises_file_not_found_error(tmp_path: Path) -> None:
    """Report a missing input file with the standard file exception."""
    with pytest.raises(FileNotFoundError):
        read_depth_map(tmp_path / "missing.dat")


@pytest.mark.parametrize("header", [b"", b"short header"])
def test_rejects_truncated_header(tmp_path: Path, header: bytes) -> None:
    """Reject files that do not contain both header dimensions."""
    path = tmp_path / "bad_header.dat"
    path.write_bytes(header)

    with pytest.raises(DepthMapFormatError, match="заголовок"):
        read_depth_map(path)


@pytest.mark.parametrize("height,width", [(0, 1), (-1, 1), (1.5, 2), (float("nan"), 1), (1, float("inf"))])
def test_rejects_invalid_dimensions(tmp_path: Path, height: float, width: float) -> None:
    """Reject dimensions that cannot describe a positive rectangular array."""
    path = tmp_path / "bad_dimensions.dat"
    _write_map(path, height, width, [])

    with pytest.raises(DepthMapFormatError, match="Height|Width"):
        read_depth_map(path)


@pytest.mark.parametrize("values", [[1.0], [1.0, 2.0, 3.0]])
def test_rejects_wrong_number_of_payload_values(tmp_path: Path, values: list[float]) -> None:
    """Reject payloads that are shorter or longer than the header describes."""
    path = tmp_path / "wrong_count.dat"
    _write_map(path, 1, 2, values)

    with pytest.raises(DepthMapFormatError, match="размер файла"):
        read_depth_map(path)


def test_rejects_payload_with_partial_double(tmp_path: Path) -> None:
    """Reject payloads whose byte length is not the required number of doubles."""
    path = tmp_path / "partial_value.dat"
    path.write_bytes(struct.pack("<dd", 1, 1) + b"\x00")

    with pytest.raises(DepthMapFormatError, match="размер файла"):
        read_depth_map(path)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_depth_values(tmp_path: Path, invalid_value: float) -> None:
    """Reject NaN and either sign of infinity in the depth data."""
    path = tmp_path / "non_finite.dat"
    _write_map(path, 1, 2, [0.0, invalid_value])

    with pytest.raises(DepthMapFormatError, match="NaN или Inf"):
        read_depth_map(path)
