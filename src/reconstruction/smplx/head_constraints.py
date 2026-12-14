"""User-specified head-marker anatomy in canonical SMPL-X coordinates.

SMPL-X faces forward along +Z and its anatomical right is -X. The model has
no measured hairline: its forehead band is an initialization/search region,
not an assertion of the participant's hairline height.
"""

import numpy as np

REGIONS = {"forehead_midline_hairline", "right_scalp", "crown"}


def head_region_mask(vertices, skin_weights, region):
    if region not in REGIONS:
        raise ValueError(f"Unsupported head marker region: {region}")
    head = skin_weights[:, 15] > 0.5
    eye_height = vertices[[9448, 9929], 1].mean()
    crown_height = vertices[head, 1].max()
    if region == "forehead_midline_hairline":
        span = crown_height - eye_height
        # A broad admissible upper-forehead band: the subject's hairline height
        # is fitted from the observed marker, never fixed at one model fraction.
        return head & (vertices[:, 1] >= eye_height + 0.30 * span) & (
            vertices[:, 1] <= eye_height + 0.95 * span) & (vertices[:, 2] > 0.025)
    if region == "right_scalp":
        return head & (vertices[:, 0] < -0.035) & (vertices[:, 1] > eye_height) & (
            vertices[:, 1] < crown_height - 0.02) & (vertices[:, 2] > -0.065) & (vertices[:, 2] < 0.055)
    return head & (vertices[:, 1] >= crown_height - 0.025)


def midline_segments(rest_triangles, x=0.0):
    """Return triangle/plane-intersection endpoints in barycentric coordinates."""
    result = np.full((len(rest_triangles), 2, 3), np.nan)
    for face, triangle in enumerate(rest_triangles):
        points = []
        for first, second in ((0, 1), (1, 2), (2, 0)):
            a, b = triangle[first, 0] - x, triangle[second, 0] - x
            if abs(a - b) < 1e-12:
                if abs(a) < 1e-10:
                    points.extend((np.eye(3)[first], np.eye(3)[second]))
            elif a * b <= 0:
                t = np.clip(-a / (b - a), 0, 1)
                point = np.zeros(3)
                point[first], point[second] = 1-t, t
                points.append(point)
        if points:
            # A vertex touching the plane is a valid zero-length segment.
            unique = np.unique(np.round(points, 12), axis=0)
            result[face] = (unique[0], unique[-1])
    return result


def fit_midline_attachment(triangles, target, rest_triangles, offset=0.0, x=0.0):
    """Fit markers along the mesh's exact sagittal-plane intersection."""
    endpoints = midline_segments(rest_triangles, x)
    eligible = np.isfinite(endpoints).all(axis=(1, 2))
    if not eligible.any():
        raise ValueError("No candidate forehead triangles cross the sagittal plane")
    selected = np.flatnonzero(eligible)
    endpoints, triangles = endpoints[eligible], triangles[:, eligible]
    points = np.einsum("bfvc,fkv->bfkc", triangles, endpoints)
    normals = np.cross(triangles[:, :, 1] - triangles[:, :, 0], triangles[:, :, 2] - triangles[:, :, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    origin = points[:, :, 0] + offset * normals
    edge = points[:, :, 1] - points[:, :, 0]
    dot = lambda a, b: np.sum(a * b, axis=(0, 2))
    t = np.clip(dot(edge, target[:, None] - origin) / np.maximum(dot(edge, edge), 1e-20), 0, 1)
    prediction = origin + t[None, :, None] * edge
    errors = ((prediction - target[:, None]) ** 2).sum(axis=-1).mean(axis=0)
    face = int(np.argmin(errors))
    weights = (1-t[face]) * endpoints[face, 0] + t[face] * endpoints[face, 1]
    return int(selected[face]), weights, float(errors[face])
