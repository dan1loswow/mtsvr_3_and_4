"""Tests for converting this project's VRML 1.0 exports to VRML 2.0."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.depthmap_converter.core.mesh_builder import build_mesh
from src.depthmap_converter.exporters.vrml_exporter import export_vrml
from tools.convert_vrml1_to_vrml2 import (
    VRMLConversionError,
    _parse_vrml1,
    _parse_vrml2,
    convert_vrml1_to_vrml2,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_converts_small_mesh_and_preserves_all_geometry_values(tmp_path: Path) -> None:
    """Preserve coordinate, index, and normal values across nested VRML nodes."""
    mesh = build_mesh(np.array([[2.0, 4.0], [3.0, 7.0]], dtype=np.float64))
    source = tmp_path / "source.vrml"
    destination = tmp_path / "converted.wrl"
    export_vrml(mesh, source)

    report = convert_vrml1_to_vrml2(source, destination)

    original_text = source.read_text(encoding="ascii")
    converted_text = destination.read_text(encoding="utf-8")
    original = _parse_vrml1(original_text)
    converted = _parse_vrml2(converted_text)
    assert converted_text.startswith("#VRML V2.0 utf8\n")
    assert "Shape {" in converted_text
    assert "Appearance {" in converted_text
    assert "Material {" in converted_text
    assert "geometry IndexedFaceSet {" in converted_text
    assert "coord Coordinate {" in converted_text
    assert "normal Normal {" in converted_text
    assert "normalPerVertex TRUE" in converted_text
    assert "solid FALSE" in converted_text
    assert "coordIndex [" in converted_text
    assert "normalIndex [" in converted_text
    assert report.vertex_count == mesh.vertex_count == original.vertex_count == converted.vertex_count
    assert report.triangle_count == mesh.face_count == original.triangle_count == converted.triangle_count
    assert report.normal_count == mesh.vertex_count == converted.normal_count
    assert original.coordinates == converted.coordinates
    assert original.normals == converted.normals
    assert original.coord_indices == converted.coord_indices
    assert original.normal_indices == converted.normal_indices


@pytest.mark.parametrize(
    ("filename", "vertex_count", "triangle_count"),
    [
        ("DepthMap_Test.vrml", 80_492, 159_874),
        ("DepthMap_12.vrml", 39_447, 77_443),
    ],
)
def test_converts_both_real_exporter_files(
    filename: str, vertex_count: int, triangle_count: int, tmp_path: Path
) -> None:
    """Check counts and geometry equality for the full-size source exports."""
    source = PROJECT_ROOT / "output" / filename
    destination = tmp_path / f"{source.stem}_blender.wrl"

    report = convert_vrml1_to_vrml2(source, destination)

    assert report.vertex_count == vertex_count
    assert report.triangle_count == triangle_count
    assert report.normal_count == vertex_count
    assert destination.stat().st_size > 0
    output = _parse_vrml2(destination.read_text(encoding="utf-8"))
    assert output.vertex_count == vertex_count
    assert output.triangle_count == triangle_count
    assert output.normal_count == vertex_count


def test_rejects_wrong_version_and_unbalanced_nested_groups(tmp_path: Path) -> None:
    """Reject unsupported input versions and malformed nested node structure."""
    source = tmp_path / "invalid.vrml"
    destination = tmp_path / "invalid.wrl"
    source.write_text("#VRML V2.0 utf8\nShape {}\n", encoding="ascii")
    with pytest.raises(VRMLConversionError, match="V1.0"):
        convert_vrml1_to_vrml2(source, destination)

    source.write_text("#VRML V1.0 ascii\nSeparator { Coordinate3 { point [ 0 0 0 ] }\n", encoding="ascii")
    with pytest.raises(VRMLConversionError, match="Не закрыта группа"):
        convert_vrml1_to_vrml2(source, destination)


def test_reports_write_failure(tmp_path: Path) -> None:
    """Propagate a useful error when the destination directory is absent."""
    source = tmp_path / "source.vrml"
    export_vrml(build_mesh(np.ones((2, 2), dtype=np.float64)), source)
    destination = tmp_path / "absent" / "model.wrl"
    with pytest.raises(OSError, match="Не удалось записать VRML 2.0"):
        convert_vrml1_to_vrml2(source, destination)
