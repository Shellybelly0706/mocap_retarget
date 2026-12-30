"""Human palm frames and finger configurations in the table coordinate system."""
import numpy as np


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def hand_goals(wrist, fingers, side):
    # LEAP +X points along the palm, +Z is dorsal. Index and ring swap on
    # the mirrored hand. The input digit order is index, middle, ring, thumb.
    forward = unit(fingers[:, 1, 0] - wrist)
    across = (fingers[:, 0, 0] - fingers[:, 2, 0]) * (1 if side == "right" else -1)
    up = unit(np.cross(forward, across))
    frame = np.stack((forward, np.cross(up, forward), up), axis=-1)
    if not np.all(np.isfinite(frame)) or np.any(np.linalg.det(frame) < .99):
        raise ValueError("Degenerate palm landmarks")
    bones = unit(np.diff(fingers, axis=2))
    proximal = bones[:, :3, 0] @ frame
    flex = np.arctan2(-proximal[..., 2], proximal[..., 0])
    spread = -np.arcsin(np.clip(proximal[..., 1], -1, 1))
    bends = np.arccos(np.clip((bones[:, :3, 1:] * bones[:, :3, :-1]).sum(-1), -1, 1))
    angles = np.column_stack((flex.ravel(), spread.ravel(), bends.reshape(-1, 2))).reshape(-1, 12)
    # Opposable thumb anatomy differs. Its tip and distal joint are fitted in
    # Cartesian space with a weak posture prior, not a copied human axis angle.
    thumb = np.broadcast_to([1.2, .4, .45, .35], (len(frame), 4))
    return frame, np.column_stack((angles, thumb))
