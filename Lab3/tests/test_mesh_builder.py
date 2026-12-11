"""Tests for building triangular meshes from depth maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.depthmap_converter.core.depth_reader import read_depth_map
from src.depthmap_converter.core.mesh_builder import Mesh, build_mesh


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _face_areas(mesh: Mesh) -> np.ndarray:
    """Return twice the area of every triangle in a mesh."""
    first_edges = mesh.vertices[mesh.faces[:, 1]] - mesh.vertices[mesh.faces[:, 0]]
    second_edges = mesh.vertices[mesh.faces[:, 2]] - mesh.vertices[mesh.faces[:, 0]]
    return np.linalg.norm(np.cross(first_edges, second_edges), axis=1)


def test_builds_two_valid_triangles_for_four_point_cell() -> None:
    """Triangulate a complete 2 by 2 cell without degenerate faces."""
    mesh = build_mesh(np.ones((2, 2), dtype=np.float64))

    assert mesh.vertices.shape == (4, 3)
    assert mesh.faces.shape == (2, 3)
    assert mesh.normals.shape == (4, 3)
    assert np.all((mesh.faces >= 0) & (mesh.faces < mesh.vertex_count))
    assert np.all(_face_areas(mesh) > 0)
    assert np.all(mesh.normals[:, 2] > 0)
    assert mesh.map_shape == (2, 2)


@pytest.mark.parametrize("missing", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_three_valid_points_make_one_triangle(missing: tuple[int, int]) -> None:
    """Create one correctly indexed, nondegenerate face for three corners."""
    depth_map = np.ones((2, 2), dtype=np.float64)
    depth_map[missing] = 0

    mesh = build_mesh(depth_map)

    assert mesh.vertices.shape == (3, 3)
    assert mesh.faces.shape == (1, 3)
    assert np.all((mesh.faces >= 0) & (mesh.faces < mesh.vertex_count))
    assert np.all(_face_areas(mesh) > 0)


def test_two_valid_points_create_vertices_but_no_faces() -> None:
    """Keep isolated points without connecting them across a missing corner."""
    mesh = build_mesh(np.array([[1.0, 0.0], [0.0, 2.0]]))

    assert mesh.vertices.shape == (2, 3)
    assert mesh.faces.shape == (0, 3)
    assert np.count_nonzero(mesh.normals) == 0
    assert np.count_nonzero(mesh.vertex_indices == -1) == 2


def test_zero_samples_are_not_vertices_or_bridges() -> None:
    """Map only valid source pixels and do not bridge diagonal gaps."""
    mesh = build_mesh(np.array([[1.0, 0.0], [0.0, 2.0]]))

    assert mesh.vertex_count == 2
    assert mesh.vertex_indices[0, 1] == -1
    assert mesh.vertex_indices[1, 0] == -1
    assert mesh.faces.size == 0


def test_xy_coordinates_are_centered_and_use_shared_scale() -> None:
    """Center X/Y and preserve aspect ratio for a non-square map."""
    mesh = build_mesh(np.ones((2, 3), dtype=np.float64))

    np.testing.assert_allclose(mesh.vertices[:, 0], [-0.5, 0.0, 0.5, -0.5, 0.0, 0.5])
    np.testing.assert_allclose(mesh.vertices[:, 1], [0.25, 0.25, 0.25, -0.25, -0.25, -0.25])
    assert mesh.xy_scale == pytest.approx(0.5)


def test_z_is_centered_on_nonzero_depth_median_and_range() -> None:
    """Invert and normalize Z relative to the median nonzero depth."""
    mesh = build_mesh(np.array([[1.0, 2.0], [3.0, 4.0]]))

    assert mesh.depth_median == pytest.approx(2.5)
    assert mesh.z_scale == pytest.approx(1.0 / 3.0)
    expected_z = -(np.array([1.0, 2.0, 3.0, 4.0]) - 2.5) / 3.0
    np.testing.assert_allclose(mesh.vertices[:, 2], expected_z)
    assert mesh.vertices[0, 2] > 0
    assert mesh.vertices[3, 2] < 0


def test_inverted_z_keeps_face_winding_and_recalculated_normals_consistent() -> None:
    """Verify normals follow the unchanged triangle winding after Z inversion."""
    mesh = build_mesh(np.array([[1.0, 2.0], [3.0, 4.0]]))
    face_edges_1 = mesh.vertices[mesh.faces[:, 1]] - mesh.vertices[mesh.faces[:, 0]]
    face_edges_2 = mesh.vertices[mesh.faces[:, 2]] - mesh.vertices[mesh.faces[:, 0]]
    face_normals = np.cross(face_edges_1, face_edges_2)
    face_areas = np.linalg.norm(face_normals, axis=1)

    assert np.isfinite(mesh.normals).all()
    assert np.all(face_areas > 0)
    np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1.0)
    assert np.all(np.einsum("ij,ij->i", face_normals, mesh.normals[mesh.faces].mean(axis=1)) > 0)
    # The same CCW faces now have opposite X/Y slope components in their normals.
    assert np.all(mesh.normals[:, 0] > 0)
    assert np.all(mesh.normals[:, 1] < 0)
    assert np.all(mesh.normals[:, 2] > 0)


def test_equal_diagonals_choose_upper_left_to_lower_right() -> None:
    """Resolve a square flat cell's diagonal tie by the specified rule."""
    mesh = build_mesh(np.ones((2, 2), dtype=np.float64))
    upper_left = mesh.vertex_indices[0, 0]
    lower_right = mesh.vertex_indices[1, 1]

    assert any(set(face) == {upper_left, lower_right, mesh.vertex_indices[1, 0]} for face in mesh.faces)
    assert any(set(face) == {upper_left, lower_right, mesh.vertex_indices[0, 1]} for face in mesh.faces)


def test_shorter_spatial_diagonal_is_selected() -> None:
    """Choose the shorter diagonal in normalized XYZ coordinates."""
    mesh = build_mesh(np.array([[1.0, 1.0], [1.0, 10.0]]))
    upper_right = mesh.vertex_indices[0, 1]
    lower_left = mesh.vertex_indices[1, 0]
    upper_left = mesh.vertex_indices[0, 0]
    lower_right = mesh.vertex_indices[1, 1]

    assert any(upper_right in face and lower_left in face for face in mesh.faces)
    assert not any(upper_left in face and lower_right in face for face in mesh.faces)


def test_normals_are_finite_unit_vectors_and_isolated_normals_are_zero() -> None:
    """Normalize normals for connected vertices and leave isolated ones zero."""
    connected_mesh = build_mesh(np.array([[1.0, 2.0], [3.0, 4.0]]))
    isolated_mesh = build_mesh(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))

    assert connected_mesh.normals.shape == connected_mesh.vertices.shape
    assert np.isfinite(connected_mesh.normals).all()
    np.testing.assert_allclose(np.linalg.norm(connected_mesh.normals, axis=1), 1.0)
    np.testing.assert_array_equal(isolated_mesh.normals, np.zeros((1, 3)))


@pytest.mark.parametrize(
    "depth_map",
    [
        np.empty((0, 2)),
        np.ones(3),
        np.array([[1.0, np.nan]]),
        np.array([[1.0, np.inf]]),
    ],
)
def test_rejects_invalid_array_values_or_dimensions(depth_map: np.ndarray) -> None:
    """Reject empty, non-2D, or non-finite input arrays."""
    with pytest.raises(ValueError):
        build_mesh(depth_map)


@pytest.mark.parametrize("depth_map", [[ [1.0] ], np.array([["1"]]), np.array([[1 + 2j]])])
def test_rejects_non_numeric_or_non_array_input(depth_map: object) -> None:
    """Require a real numeric NumPy array as the public input type."""
    with pytest.raises(TypeError):
        build_mesh(depth_map)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("filename", "expected_vertices", "expected_faces"),
    [
        ("DepthMap_Test.dat", 80_492, 159_874),
        ("DepthMap_12.dat", 39_447, 77_443),
    ],
)
def test_builds_mesh_for_supplied_maps(
    filename: str, expected_vertices: int, expected_faces: int
) -> None:
    """Build each supplied map and verify mesh array sizes and indices."""
    depth_map = read_depth_map(PROJECT_ROOT / "data" / filename)

    mesh = build_mesh(depth_map)

    assert mesh.vertex_count == expected_vertices
    assert mesh.face_count == expected_faces
    assert mesh.normals.shape == (expected_vertices, 3)
    assert np.all((mesh.faces >= 0) & (mesh.faces < expected_vertices))
