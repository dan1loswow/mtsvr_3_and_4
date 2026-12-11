"""Tests for VRML 1.0 ASCII mesh export."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

import numpy as np
import pytest

from src.depthmap_converter.core.depth_reader import read_depth_map
from src.depthmap_converter.core.mesh_builder import Mesh, build_mesh
from src.depthmap_converter.exporters.vrml_exporter import VRMLExportError, export_vrml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _small_mesh() -> Mesh:
    """Build a small non-flat surface with identifiable coordinates and normals."""
    return build_mesh(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64))


def _array_block(text: str, node: str, field: str) -> str:
    """Return the body of a bracketed VRML node field."""
    match = re.search(rf"\b{node}\s*\{{.*?\b{field}\s*\[(.*?)\]", text, re.DOTALL)
    assert match, f"Missing {node}.{field} array"
    return match.group(1)


def _parse_vectors(text: str, node: str, field: str) -> np.ndarray:
    """Parse a list of three-component values from a VRML field."""
    values = [float(value) for value in re.findall(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", _array_block(text, node, field))]
    assert len(values) % 3 == 0
    return np.asarray(values).reshape((-1, 3))


def _parse_faces(text: str, field: str = "coordIndex") -> list[tuple[int, int, int]]:
    """Parse -1-delimited triangle index records from IndexedFaceSet."""
    raw = _array_block(text, "IndexedFaceSet", field)
    indices = [int(value) for value in re.findall(r"-?\d+", raw)]
    groups: list[list[int]] = []
    current: list[int] = []
    for index in indices:
        if index == -1:
            assert len(current) == 3, f"Expected a triangle before -1, got {current}"
            groups.append(current)
            current = []
        else:
            current.append(index)
    assert not current
    return [tuple(group) for group in groups]


def test_exports_vrml_10_nodes_coordinates_normals_and_indices(tmp_path: Path) -> None:
    """Preserve a small mesh's coordinate, normal, and face arrays exactly."""
    mesh = _small_mesh()
    output = tmp_path / "small.vrml"

    assert export_vrml(mesh, output) == output
    text = output.read_text(encoding="ascii")

    assert text.startswith("#VRML V1.0 ascii\n")
    assert "Separator {" in text
    assert "Material {" in text
    assert "Coordinate3 {" in text
    assert "Normal {" in text
    assert "NormalBinding {\n    value PER_VERTEX_INDEXED" in text
    assert "IndexedFaceSet {" in text
    assert "shapeType UNKNOWN_SHAPE_TYPE" in text
    assert "shapeType SOLID" not in text
    np.testing.assert_array_equal(_parse_vectors(text, "Coordinate3", "point"), mesh.vertices)
    np.testing.assert_array_equal(_parse_vectors(text, "Normal", "vector"), mesh.normals)
    exported_faces = _parse_faces(text)
    exported_normals = _parse_faces(text, "normalIndex")
    assert exported_faces == [tuple(map(int, face)) for face in mesh.faces]
    assert exported_normals == exported_faces
    assert len(exported_faces) == mesh.face_count
    assert max(max(face) for face in exported_faces) < mesh.vertex_count


@pytest.mark.parametrize(
    ("filename", "vertex_count", "face_count"),
    [
        ("DepthMap_Test.dat", 80_492, 159_874),
        ("DepthMap_12.dat", 39_447, 77_443),
    ],
)
def test_exports_both_source_maps(
    filename: str, vertex_count: int, face_count: int, tmp_path: Path
) -> None:
    """Export the original maps without changing their established meshes."""
    mesh = build_mesh(read_depth_map(PROJECT_ROOT / "data" / filename))
    output = tmp_path / f"{Path(filename).stem}.vrml"
    export_vrml(mesh, output)

    text = output.read_text(encoding="ascii")
    vertices = _parse_vectors(text, "Coordinate3", "point")
    normals = _parse_vectors(text, "Normal", "vector")
    faces = _parse_faces(text)
    normal_faces = _parse_faces(text, "normalIndex")
    assert vertices.shape == (vertex_count, 3)
    assert normals.shape == (vertex_count, 3)
    assert len(faces) == face_count
    assert len(normal_faces) == face_count
    assert all(0 <= index < vertex_count for face in faces for index in face)
    assert all(0 <= index < vertex_count for face in normal_faces for index in face)
    assert np.isfinite(vertices).all()
    assert np.isfinite(normals).all()
    np.testing.assert_array_equal(vertices, mesh.vertices)
    np.testing.assert_array_equal(normals, mesh.normals)


def test_rejects_empty_mesh(tmp_path: Path) -> None:
    """Reject a mesh with no vertices before writing a file."""
    empty = Mesh(
        vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=np.int64),
        normals=np.empty((0, 3)), vertex_indices=np.empty((0, 0), dtype=np.int64),
        map_shape=(0, 0), depth_median=0, xy_scale=1, z_scale=1,
    )
    with pytest.raises(VRMLExportError, match="непустой"):
        export_vrml(empty, tmp_path / "empty.vrml")


def test_rejects_out_of_range_face_index(tmp_path: Path) -> None:
    """Reject invalid topology rather than repairing it silently."""
    mesh = _small_mesh()
    invalid = replace(mesh, faces=np.array([[0, 1, mesh.vertex_count]], dtype=np.int64))
    with pytest.raises(VRMLExportError, match="выходит за пределы"):
        export_vrml(invalid, tmp_path / "bad-index.vrml")


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        ("vertices", np.nan, "Координаты вершин"),
        ("vertices", np.inf, "Координаты вершин"),
        ("normals", np.nan, "Нормали"),
        ("normals", -np.inf, "Нормали"),
    ],
)
def test_rejects_non_finite_values(
    field: str, bad_value: float, message: str, tmp_path: Path
) -> None:
    """Reject NaN and infinity in either coordinates or normals."""
    mesh = _small_mesh()
    array = getattr(mesh, field).copy()
    array[0, 0] = bad_value
    invalid = replace(mesh, **{field: array})
    with pytest.raises(VRMLExportError, match=message):
        export_vrml(invalid, tmp_path / "non-finite.vrml")


def test_rejects_malformed_face_shape_and_normal_count(tmp_path: Path) -> None:
    """Reject non-triangle faces and mismatched normal arrays."""
    mesh = _small_mesh()
    with pytest.raises(VRMLExportError, match="треугольники"):
        export_vrml(replace(mesh, faces=np.array([[0, 1, 2, 3]])), tmp_path / "quad.vrml")
    with pytest.raises(VRMLExportError, match="одна нормаль"):
        export_vrml(replace(mesh, normals=mesh.normals[:-1]), tmp_path / "normals.vrml")


def test_reports_destination_write_failure(tmp_path: Path) -> None:
    """Return a clear filesystem error when the parent directory is absent."""
    with pytest.raises(OSError, match="Не удалось записать VRML-файл"):
        export_vrml(_small_mesh(), tmp_path / "missing" / "model.vrml")
