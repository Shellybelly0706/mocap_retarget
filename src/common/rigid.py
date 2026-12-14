"""Rigid fits and coordinate transforms shared by the pipeline stages."""
import numpy as np


def rigid_pose(source, target):
    """Proper rigid transform, without scale changes or temporal alignment."""
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source-a).T @ (target-b))
    correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ correction @ u.T
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, b-rotation@a
    residual = np.linalg.norm(source@rotation.T+pose[:3, 3]-target, axis=1)
    return pose, residual


def _check_rotations(rotations: np.ndarray) -> None:
    if (rotations.shape[-2:] != (3, 3) or not np.isfinite(rotations).all()
            or not np.allclose(rotations.swapaxes(-1, -2) @ rotations, np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-6)):
        raise ValueError("Expected finite proper rotation matrices")


def inverse_transform(matrix: np.ndarray) -> np.ndarray:
    """Invert a rigid 4x4 transform, including the rotated translation."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Expected a rigid homogeneous 4x4 transform")
    _check_rotations(matrix[:3, :3])
    if not np.isfinite(matrix[:3, 3]).all():
        raise ValueError("Translation must be finite")
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result
