"""Build a triangular surface mesh from a two-dimensional depth map."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class Mesh:
    """Triangular mesh and metadata linking it to its source depth map.

    ``vertex_indices`` has the same shape as the source map and contains a
    vertex index for each nonzero sample, or ``-1`` for an absent sample.
    Coordinates use the agreed conditional, dimensionless scale.
    """

    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]
    normals: NDArray[np.float64]
    vertex_indices: NDArray[np.int64]
    map_shape: tuple[int, int]
    depth_median: float
    xy_scale: float
    z_scale: float

    @property
    def vertex_count(self) -> int:
        """Return the number of vertices in the mesh."""
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        """Return the number of triangular faces in the mesh."""
        return int(self.faces.shape[0])


def build_mesh(depth_map: NDArray[np.number]) -> Mesh:
    """Convert nonzero depth samples into vertices and triangular faces.

    The map is centered in X and Y. X/Y use ``1 / max(width - 1,
    height - 1)`` as the common scale. Z is centered around the median
    nonzero depth, inverted, and normalized by the nonzero depth range. If all valid
    depths are identical, Z is zero for every vertex and a unit Z scale is
    recorded because the range based scale is undefined in that case.

    Cells with four valid corners are split along the shorter 3D diagonal;
    a tie selects the upper-left to lower-right diagonal. Cells with exactly
    three valid corners produce one face. Other cells produce no faces.
    Face winding follows the centered image axes and is consistent across
    the surface. Vertex normals are area-weighted sums of adjacent face
    normals; isolated vertices receive a zero vector.

    Args:
        depth_map: Nonempty, finite, real numeric array shaped
            ``(height, width)``. Zero values mark absent samples.

    Returns:
        A :class:`Mesh` containing vertices, faces, vertex normals, and a
        source-pixel-to-vertex index map.

    Raises:
        TypeError: If the input is not a real numeric NumPy array.
        ValueError: If the array is empty, not two-dimensional, or contains
            NaN or infinity.
    """
    if not isinstance(depth_map, np.ndarray):
        raise TypeError("depth_map должен быть двумерным массивом NumPy.")
    if depth_map.ndim != 2:
        raise ValueError(f"Ожидался двумерный массив глубины, получена форма {depth_map.shape}.")
    if depth_map.shape[0] == 0 or depth_map.shape[1] == 0:
        raise ValueError("Массив карты глубины не должен быть пустым.")
    if (
        not np.issubdtype(depth_map.dtype, np.number)
        or np.issubdtype(depth_map.dtype, np.complexfloating)
    ):
        raise TypeError(f"Ожидался вещественный числовой массив, получен тип {depth_map.dtype}.")

    depth_values = np.asarray(depth_map, dtype=np.float64)
    if not np.isfinite(depth_values).all():
        raise ValueError("Карта глубины содержит NaN или Inf.")

    height, width = depth_values.shape
    valid_mask = depth_values != 0
    valid_depths = depth_values[valid_mask]
    vertex_count = int(valid_depths.size)
    vertex_indices = np.full((height, width), -1, dtype=np.int64)
    if vertex_count == 0:
        return Mesh(
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int64),
            normals=np.empty((0, 3), dtype=np.float64),
            vertex_indices=vertex_indices,
            map_shape=(height, width),
            depth_median=0.0,
            xy_scale=1.0 / max(width - 1, height - 1, 1),
            z_scale=1.0,
        )

    depth_median = float(np.median(valid_depths))
    depth_min = float(valid_depths.min())
    depth_max = float(valid_depths.max())
    depth_range = depth_max - depth_min
    z_scale = 1.0 / depth_range if depth_range > 0 else 1.0
    xy_scale = 1.0 / max(width - 1, height - 1, 1)

    rows, columns = np.nonzero(valid_mask)
    vertex_indices[rows, columns] = np.arange(vertex_count, dtype=np.int64)
    vertices = np.empty((vertex_count, 3), dtype=np.float64)
    vertices[:, 0] = (columns - (width - 1) / 2.0) * xy_scale
    vertices[:, 1] = ((height - 1) / 2.0 - rows) * xy_scale
    vertices[:, 2] = -(valid_depths - depth_median) * z_scale
    if not np.isfinite(vertices).all():
        raise ValueError("Нормирование карты глубины привело к NaN или Inf в координатах.")

    faces = _build_faces(vertices, vertex_indices)
    normals = _calculate_vertex_normals(vertices, faces)
    return Mesh(
        vertices=vertices,
        faces=faces,
        normals=normals,
        vertex_indices=vertex_indices,
        map_shape=(height, width),
        depth_median=depth_median,
        xy_scale=xy_scale,
        z_scale=z_scale,
    )


def _build_faces(
    vertices: NDArray[np.float64], vertex_indices: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Triangulate each source-map cell according to its valid corners."""
    if vertex_indices.shape[0] < 2 or vertex_indices.shape[1] < 2:
        return np.empty((0, 3), dtype=np.int64)

    top_left = vertex_indices[:-1, :-1]
    top_right = vertex_indices[:-1, 1:]
    bottom_left = vertex_indices[1:, :-1]
    bottom_right = vertex_indices[1:, 1:]
    corners = (top_left, top_right, bottom_left, bottom_right)
    valid_count = sum(corner >= 0 for corner in corners)

    face_groups: list[NDArray[np.int64]] = []
    four_valid = valid_count == 4
    if np.any(four_valid):
        top_left_to_bottom_right = _edge_lengths_squared(
            vertices, top_left[four_valid], bottom_right[four_valid]
        )
        top_right_to_bottom_left = _edge_lengths_squared(
            vertices, top_right[four_valid], bottom_left[four_valid]
        )
        choose_first_diagonal = top_left_to_bottom_right <= top_right_to_bottom_left
        tl = top_left[four_valid]
        tr = top_right[four_valid]
        bl = bottom_left[four_valid]
        br = bottom_right[four_valid]

        if np.any(choose_first_diagonal):
            face_groups.append(
                np.column_stack((tl[choose_first_diagonal], bl[choose_first_diagonal], br[choose_first_diagonal]))
            )
            face_groups.append(
                np.column_stack((tl[choose_first_diagonal], br[choose_first_diagonal], tr[choose_first_diagonal]))
            )
        choose_second_diagonal = ~choose_first_diagonal
        if np.any(choose_second_diagonal):
            face_groups.append(
                np.column_stack((tl[choose_second_diagonal], bl[choose_second_diagonal], tr[choose_second_diagonal]))
            )
            face_groups.append(
                np.column_stack((tr[choose_second_diagonal], bl[choose_second_diagonal], br[choose_second_diagonal]))
            )

    three_valid = valid_count == 3
    if np.any(three_valid):
        tl = top_left[three_valid]
        tr = top_right[three_valid]
        bl = bottom_left[three_valid]
        br = bottom_right[three_valid]
        has_tl = tl >= 0
        has_tr = tr >= 0
        has_bl = bl >= 0
        has_br = br >= 0
        face_groups.extend(
            (
                np.column_stack((tr[~has_tl], bl[~has_tl], br[~has_tl])),
                np.column_stack((tl[~has_tr], bl[~has_tr], br[~has_tr])),
                np.column_stack((tl[~has_bl], br[~has_bl], tr[~has_bl])),
                np.column_stack((tl[~has_br], bl[~has_br], tr[~has_br])),
            )
        )

    nonempty_groups = [group for group in face_groups if group.size]
    if not nonempty_groups:
        return np.empty((0, 3), dtype=np.int64)
    faces = np.concatenate(nonempty_groups, axis=0).astype(np.int64, copy=False)

    if np.any(faces < 0) or np.any(faces >= vertices.shape[0]):
        raise RuntimeError("Построенная грань ссылается на несуществующую вершину.")
    if np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])):
        raise RuntimeError("Построен вырожденный треугольник с повторяющимися индексами.")

    face_vectors_1 = vertices[faces[:, 1]] - vertices[faces[:, 0]]
    face_vectors_2 = vertices[faces[:, 2]] - vertices[faces[:, 0]]
    doubled_areas = np.linalg.norm(np.cross(face_vectors_1, face_vectors_2), axis=1)
    if not np.isfinite(doubled_areas).all() or np.any(doubled_areas == 0):
        raise RuntimeError("Построена грань с нулевой или некорректной площадью.")
    return faces


def _edge_lengths_squared(
    vertices: NDArray[np.float64],
    start_indices: NDArray[np.int64],
    end_indices: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Return squared 3D distances for corresponding pairs of vertices."""
    differences = vertices[start_indices] - vertices[end_indices]
    return np.einsum("ij,ij->i", differences, differences)


def _calculate_vertex_normals(
    vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Accumulate area-weighted face normals and normalize per vertex."""
    normals = np.zeros_like(vertices)
    if faces.size == 0:
        return normals

    face_vectors_1 = vertices[faces[:, 1]] - vertices[faces[:, 0]]
    face_vectors_2 = vertices[faces[:, 2]] - vertices[faces[:, 0]]
    face_normals = np.cross(face_vectors_1, face_vectors_2)
    if not np.isfinite(face_normals).all():
        raise ValueError("Расчёт нормалей привёл к NaN или Inf.")
    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)

    lengths = np.linalg.norm(normals, axis=1)
    has_normal = lengths > 0
    normals[has_normal] /= lengths[has_normal, np.newaxis]
    if not np.isfinite(normals).all():
        raise ValueError("Нормализация нормалей привела к NaN или Inf.")
    return normals
