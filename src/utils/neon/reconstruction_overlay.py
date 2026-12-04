"""Display-only cube frames and source-image AprilTag annotations."""
from __future__ import annotations

import numpy as np


CUBE_LABELS = ("red 5cm", "blue 5cm", "red 7cm", "blue 7cm")
AXIS_COLORS = ([1., .1, .1, 1.], [.1, .9, .2, 1.], [.1, .35, 1., 1.])


def add_cube_frames(scene, poses, sources, observed, motion_states=None):
    """Append RGB axes at cube centres using the actual displayed 6-DoF poses.

    X/Y/Z are the cube body's local axes; +Z points toward its top tag. Held
    poses retain their frame too. No geometry is added before first observation.
    """
    import mujoco

    needed = 4 * np.count_nonzero(np.asarray(sources) >= 0)
    if scene.ngeom + needed > scene.maxgeom:
        raise ValueError("Not enough scene geometry capacity for cube frames")

    def geom(kind, position, color, label=""):
        item = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(item, kind, np.zeros(3), np.asarray(position),
                           np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
        item.category = mujoco.mjtCatBit.mjCAT_DECOR
        item.label = label
        scene.ngeom += 1
        return item

    for tag, source in enumerate(sources):
        if source < 0:
            continue
        pose = poses[source, tag]
        origin, rotation = pose[:3, 3], pose[:3, :3]
        for axis, color in enumerate(AXIS_COLORS):
            direction = rotation[:, axis]
            arrow = geom(mujoco.mjtGeom.mjGEOM_ARROW, origin, color)
            mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, .003,
                                origin, origin + .16 * direction)
        state = "" if observed[tag] else " HELD"
        if motion_states is not None:state=" "+("REST","INTERACTION","SETTLING")[int(motion_states[tag])]
        geom(mujoco.mjtGeom.mjGEOM_LABEL,
             origin + rotation @ [0., 0., .115], [1., 1., 1., 1.],
             label=f"ID {tag}{state}")


def annotate_tag_detections(image, detections, source_size, *, frame, times,
                            sources, observed, errors, source_times=None, pose_sources=None, hud_outside=False, motion_states=None):
    """Return annotated BGR pixels; outlines are current raw detections only.

    Coordinates are scaled from the native distorted recording, without camera
    rectification or projected/frozen boxes. A separate HUD reports held poses.
    """
    import cv2

    output = image.copy()
    if source_times is None:
        source_times = times
    height, width = output.shape[:2]
    scale = np.array([width / source_size[0], height / source_size[1]])
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_scale = max(.42, width / 2400)
    line_height = int(round(25 * width / 1200))
    line_height = max(20, line_height)
    thickness = max(1, round(width / 800))
    colors = ((70, 70, 245), (255, 170, 65), (70, 70, 245),
              (255, 170, 65), (60, 230, 245))  # OpenCV BGR

    def text_box(text, x, y, color):
        (w, h), baseline = cv2.getTextSize(text, font, text_scale, 1)
        x = int(np.clip(x, 2, max(2, width - w - 10)))
        y = int(np.clip(y, h + 5, max(h + 5, height - baseline - 5)))
        cv2.rectangle(output, (x - 3, y - h - 4),
                      (x + w + 4, y + baseline + 3), (25, 25, 25), -1)
        cv2.putText(output, text, (x, y), font, text_scale,
                    color, 1, cv2.LINE_AA)
        return (x - 3, y - h - 4, x + w + 4, y + baseline + 3)

    # Reserve the upper band for legible current-pose state, independent of
    # whether a tag was decoded or its PnP pose passed reconstruction checks.
    hud_bottom = 6 * line_height + 8
    image_offset=0
    if hud_outside:
        image_offset=hud_bottom
        output=np.pad(output,((hud_bottom,0),(0,0),(0,0)),constant_values=0)
        height+=hud_bottom
    cv2.rectangle(output, (0, 0), (width, hud_bottom), (25, 25, 25), -1)
    cv2.putText(output, f"tagStandard52h13 | frame {frame} | {times[frame]:.3f}s | detections {len(detections)}",
                (10, line_height), font, text_scale, (240, 240, 240), 1, cv2.LINE_AA)
    by_id = {int(d["id"]): d for d in detections}
    for tag, label in enumerate(CUBE_LABELS):
        source = int(sources[tag])
        if observed[tag]:
            kind=int(pose_sources[tag]) if pose_sources is not None else 1
            state = ('TRACKED IMAGE POSE' if kind==2 else 'INITIAL RGB ESTIMATE' if kind==3 else
                     f"POSE OK | reproj {errors[tag]:.2f}px" if np.isfinite(errors[tag]) else 'TAG POSE')
        elif source >= 0:
            state = f"HELD {times[frame] - source_times[source]:.2f}s"
        else:
            state = "HIDDEN (no valid pose)"
        if motion_states is not None:
            evidence='TAG OBSERVED' if observed[tag] and (pose_sources is None or int(pose_sources[tag])==1) else 'IMAGE TRACK' if observed[tag] and int(pose_sources[tag])==2 else 'MODEL ESTIMATE'
            state=('REST ON TABLE','INTERACTION ESTIMATE','GRAVITY SETTLING')[int(motion_states[tag])]+' | '+evidence
        found = by_id.get(tag)
        quality = (f" | margin {found['margin']:.0f} H{found['hamming']}"
                   if found else " | no detection")
        cv2.putText(output, f"ID {tag} {label}: {state}{quality}",
                    (10, (tag + 2) * line_height), font, text_scale,
                    colors[tag], 1, cv2.LINE_AA)
    cv2.putText(output, "ID 4 table: initial calibration only | boxes = current detections",
                (10, 6 * line_height), font, text_scale, colors[4], 1, cv2.LINE_AA)

    occupied = [(0, 0, width, hud_bottom)]
    for detection in detections:
        tag = int(detection["id"])
        corners = np.asarray(detection["corners"], dtype=float)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            continue
        points = np.rint(corners * scale).astype(np.int32)
        points[:,1]+=image_offset
        color = colors[tag] if 0 <= tag < len(colors) else (200, 200, 200)
        if 0 <= tag < 4 and not observed[tag]:
            color = (0, 180, 255)  # detected, but no accepted current cube pose
        cv2.polylines(output, [points], True, color, thickness, cv2.LINE_AA)
        for index, point in enumerate(points):
            cv2.circle(output, tuple(point), 3 if index == 0 else 2,
                       (255, 255, 255), -1, cv2.LINE_AA)
        centre = np.rint(points.mean(axis=0)).astype(int)
        cv2.drawMarker(output, tuple(centre), color, cv2.MARKER_CROSS, 9, 1)
        label = f"ID {tag} " + (CUBE_LABELS[tag] if 0 <= tag < 4 else "table" if tag == 4 else "tag")
        if 0 <= tag < 4 and not observed[tag]:
            label += " (pose rejected)"
        (w, h), baseline = cv2.getTextSize(label, font, text_scale, 1)
        x = int(np.clip(points[:, 0].max() + 10, 4, max(4, width - w - 10)))
        y = int(np.clip(points[:, 1].min(), h + 6, height - baseline - 6))
        # Shift colliding labels to a free row and connect them to their tag.
        for _ in range(max(1, height // line_height)):
            rect = (x - 3, y - h - 4, x + w + 4, y + baseline + 3)
            if not any(rect[0] < r[2] and rect[2] > r[0] and
                       rect[1] < r[3] and rect[3] > r[1] for r in occupied):
                break
            y += line_height
            if y + baseline + 6 >= height:
                y = hud_bottom + h + 8
        cv2.line(output, tuple(centre), (x, y - h // 2), color, 1, cv2.LINE_AA)
        occupied.append(text_box(label, x, y, color))
    return output
