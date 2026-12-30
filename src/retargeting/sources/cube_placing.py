"""Frame-aligned SMPL-X hands and image-confirmed transport windows in 1210/3."""
from dataclasses import dataclass
import json

import numpy as np

from common.scene.geometry import load_table_reference

# SMPL-X neutral topology, ordered as the four LEAP digits.
TIPS = np.array([[4933, 5058, 5169, 5361], [7669, 7794, 7905, 8079]])
DIGITS = ("Index", "Middle", "Ring", "Thumb")


@dataclass(frozen=True)
class Clip:
    tag: int
    start: int
    stop: int
    pick: int
    place: int
    side: str
    distance_m: tuple


def windows(events, times, fingers, cubes, states):
    """Use image events for segmentation and hand proximity for side selection only."""
    pending, transfers = {}, []
    for event in events:
        tag, row = event["cube"], event["row"]
        if event["event"] == "image motion confirmed":
            pending[tag] = row
        elif event["event"] == "image-stationary supported placement" and tag in pending:
            first = pending.pop(tag)
            rows = np.arange(first, row)
            valid = rows[states[rows, tag] == 2]
            if not len(valid):
                raise ValueError(f"No supported motion estimates for tag {tag}")
            centre = fingers[valid].mean(axis=2)
            dist = np.median(np.linalg.norm(centre - cubes[valid, tag, None], axis=-1), axis=0)
            if not np.isfinite(dist).all() or abs(dist[0] - dist[1]) < .02:
                raise ValueError(f"Ambiguous active hand at row {first}")
            transfers.append((first, row, tag, ("left", "right")[np.argmin(dist)], tuple(dist)))
    if not transfers or pending:
        raise ValueError("Missing or unfinished cube transfers")
    for i, (first, last, tag, side, dist) in enumerate(transfers):
        # Keep approach and release at native timestamps, without duplicate rows.
        lo = (transfers[i - 1][1] + first) // 2 + 1 if i else 0
        hi = (last + transfers[i + 1][0]) // 2 + 1 if i + 1 < len(transfers) else len(times)
        start = max(lo, int(np.searchsorted(times, times[first] - 400_000_000)))
        stop = min(hi, int(np.searchsorted(times, times[last] + 350_000_000)))
        if not start <= first < last < stop:
            raise ValueError("Overlapping transport events")
        yield Clip(tag, start, stop, first, last, side, dist)


def load(scene):
    report = json.loads((scene / "report.json").read_text())
    hands = scene.parent / "hands"
    with (np.load(scene / "poses.npz") as z, np.load(hands / "body_global.npz") as h,
          np.load(hands / "smplx_fit.npz") as fit):
        for key in ("timestamp_ns", "source_video_frames"):
            if not (np.array_equal(z[key], h[key]) and np.array_equal(h[key], fit[key])):
                raise ValueError(f"Fitted hand and object {key} differ")
        if not np.array_equal(h["source_sample_rows"], fit["source_sample_rows"]):
            raise ValueError("Mocap rows differ between the fit and exported mesh")
        times = h["timestamp_ns"]
        if np.any(np.diff(times) <= 0):
            raise ValueError("Expected strictly increasing timestamps")
        labels = fit["staged_hand_marker_semantics"].tolist()
        ids = [[labels.index(side + digit) for digit in DIGITS] for side in "LR"]
        joints = h["joints"]
        chains = np.stack([joints[:, start:start + 15].reshape(len(times), 5, 3, 3)[:, [0, 1, 3, 4]]
                           for start in (25, 40)], axis=1)
        table = np.array(load_table_reference()["T_global_from_table"])
        tips = h["vertices"][:, TIPS]
        tracks = z["mocap_cube_tracking"]
        states = z["mocap_cube_tracking_state"]
        clips = list(windows(report["object_tracking"]["events"], times, tips, tracks[:, :, :3, 3], states))
        def local(points):
            return (points - table[:3, 3]) @ table[:3, :3]
        data = dict(timestamp_ns=times, source_video_frames=h["source_video_frames"],
                    source_sample_rows=h["source_sample_rows"], observed_marker_valid=h["observed_marker_valid"],
                    wrist_valid=fit["staged_hand_wrist_marker_valid"], tip_valid=fit["staged_hand_observed_valid"][:, ids],
                    wrist=local(joints[:, 20:22]), fingers=local(np.concatenate((chains, tips[..., None, :]), axis=3)),
                    cube_reference=np.linalg.inv(table) @ tracks, cube_tracking_state=states,
                    cube_valid=z["mocap_cube_valid"])
    return clips, data
