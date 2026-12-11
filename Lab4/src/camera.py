"""Матрицы камеры и проекция вершин."""
import numpy as np


def camera_space(points, position, target, up=(0, 1, 0)):
    eye, target, up = map(lambda x: np.asarray(x, dtype=float), (position, target, up))
    forward = target - eye
    forward /= max(np.linalg.norm(forward), 1e-15)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-12:
        right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    actual_up = np.cross(right, forward)
    basis = np.stack((right, actual_up, forward))
    return (points - eye) @ basis.T, basis
