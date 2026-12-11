"""Преобразование регулярной карты глубины в треугольную сетку."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    candidate_triangles: int = 0

    @property
    def skipped_triangles(self) -> int:
        return self.candidate_triangles - len(self.faces)


def build_mesh(depth: np.ndarray, max_depth_jump: float | None = None) -> Mesh:
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2 or min(depth.shape) < 2:
        raise ValueError("Карта глубины должна быть двумерной и иметь размер не менее 2x2")
    valid = np.isfinite(depth) & (depth > 0)
    ids = np.full(depth.shape, -1, dtype=np.int64)
    ys, xs = np.nonzero(valid)
    ids[ys, xs] = np.arange(len(xs))
    vertices = np.column_stack((xs, -ys, depth[ys, xs])).astype(np.float64)
    # Fixed diagonal and consistent winding. Requiring all four corners of a
    # cell prevents either triangle from bridging a zero-depth sample.
    a, b = ids[:-1, :-1], ids[:-1, 1:]
    c, d = ids[1:, 1:], ids[1:, :-1]
    valid_cells = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    if max_depth_jump is not None:
        cell_depth = np.stack((depth[:-1, :-1], depth[:-1, 1:], depth[1:, 1:], depth[1:, :-1]))
        valid_cells &= (np.max(cell_depth, axis=0) - np.min(cell_depth, axis=0)) <= max_depth_jump
    first = np.stack((a[valid_cells], d[valid_cells], c[valid_cells]), axis=1)
    second = np.stack((a[valid_cells], c[valid_cells], b[valid_cells]), axis=1)
    faces = np.concatenate((first, second), axis=0).astype(np.int64, copy=False)
    candidates = 2 * (depth.shape[0] - 1) * (depth.shape[1] - 1)
    return Mesh(vertices, faces.reshape((-1, 3)), candidates)
