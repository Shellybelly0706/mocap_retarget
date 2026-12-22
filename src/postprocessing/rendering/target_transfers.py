"""Replay annotated transfers between table targets on the recording's native clock."""
import json
from pathlib import Path

import numpy as np


def transfer_tracks(scene_path, recording, model, data, arrays):
    """Return table-local body positions, indexed by aligned frame for seekable replay."""
    if not scene_path or Path(scene_path).suffix != '.json':
        return {}
    spec = json.loads(Path(scene_path).read_text())
    motion = spec.get('transfer_tracking')
    recording = Path(recording)
    if not motion:
        return {}
    if motion['recording'] != f'{recording.parent.parent.name}/{recording.name}':
        raise ValueError(f'These source-frame annotations belong to recording {motion["recording"]}')
    labels = arrays['raw_marker_names'].tolist()
    frames, stamps = arrays['source_video_frames'], arrays['timestamp_ns']
    marker_local = np.full((len(frames), 3), np.nan)
    if motion['marker'] in labels:
        marker = arrays['raw_markers'][:, labels.index(motion['marker'])]
        table_id = model.body('test_table').id
        marker_local = (marker - data.xpos[table_id]) @ data.xmat[table_id].reshape(3, 3)
    tracks = {}
    for item in spec['objects']:
        if 'transfers' not in item:
            continue
        body_id = model.body(item['name']).id
        position = model.body_pos[body_id].copy()
        track = np.tile(position, (len(frames), 1))
        source = item['target']
        previous_end = -1
        for transfer in item['transfers']:
            first, last = transfer['source_frames']
            if not previous_end < first < last:
                raise ValueError(f'Invalid transfer interval for {item["name"]}')
            previous_end = last
            target = transfer['to']
            # Target cup bodies and prop bodies share the measured table frame.
            anchors = motion['target_bodies']
            delta = model.body_pos[model.body(anchors[target]).id] - model.body_pos[model.body(anchors[source]).id]
            rows = np.flatnonzero((frames >= first) & (frames <= last))
            if len(rows):
                track[rows] = np.nan
                hand = marker_local[rows]
                if frames[rows[0]] == first and frames[rows[-1]] == last and np.isfinite(hand[[0, -1]]).all():
                    times = stamps[rows] - stamps[rows[0]]
                    weight = (times / times[-1])[:, None]
                    # Register the measured hand excursion to the two seated poses.
                    track[rows] = position + (hand - hand[0]) + weight * (delta - (hand[-1] - hand[0]))
                track[frames == first] = position
                track[frames == last] = position + delta
            position = position + delta
            track[frames > last] = position
            source = target
        tracks[body_id] = track
    return tracks
