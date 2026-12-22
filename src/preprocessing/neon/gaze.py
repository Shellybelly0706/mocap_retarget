"""Align recorded Neon gaze in native scene-camera pixels to video timestamps."""
import ast
from pathlib import Path

import numpy as np


def _records(folder, kind, part):
    dtype = np.dtype(ast.literal_eval((folder / f'{kind}.dtype').read_text()))
    path = folder / f'{kind} {part}.raw'
    if dtype.hasobject or dtype.itemsize == 0 or path.stat().st_size % dtype.itemsize:
        raise ValueError(f'Invalid Neon record format in {path}')
    return np.fromfile(path, dtype=dtype)


def _in_events(folder, kind, part, times):
    if not (folder / f'{kind} {part}.raw').is_file():
        return np.zeros(len(times), dtype=bool)
    events = _records(folder, kind, part)
    if kind == 'fixations':
        events = events[events['event_type'] == 1]
    # Native intervals are half-open. Count starts and ends independently to cover overlaps.
    return (np.searchsorted(np.sort(events['start_timestamp_ns']), times, side='right') >
            np.searchsorted(np.sort(events['end_timestamp_ns']), times, side='right'))


def sample_gaze(recording, timestamps, resolution, max_offset_ns=10_000_000):
    folder = Path(recording)
    timestamps = np.asarray(timestamps, dtype=np.int64)
    count = len(timestamps)
    result = dict(timestamp_ns=timestamps, native_xy=np.full((count, 2), np.nan),
                  sample_timestamp_ns=np.full(count, -1, dtype=np.int64), valid=np.zeros(count, bool),
                  fixation=np.zeros(count, bool), blink=np.zeros(count, bool), worn=np.zeros(count, bool))
    best_offset = np.full(count, max_offset_ns + 1, dtype=np.int64)
    for path in sorted(folder.glob('gaze ps*.raw')):
        part = path.stem.split()[-1]
        gaze = _records(folder, 'gaze', part)
        times = np.fromfile(folder / f'gaze {part}.time', dtype='<i8')
        if len(times) != len(gaze) or np.any(np.diff(times) < 0):
            raise ValueError(f'Inconsistent gaze timestamps in {path}')
        if not len(times):
            continue
        hi = np.searchsorted(times, timestamps).clip(0, len(times) - 1)
        lo = (hi - 1).clip(0)
        row = np.where(np.abs(times[lo] - timestamps) <= np.abs(times[hi] - timestamps), lo, hi)
        offset = np.abs(times[row] - timestamps)
        use = (timestamps >= times[0]) & (timestamps <= times[-1]) & (offset < best_offset)
        best_offset[use] = offset[use]
        indices = row[use]
        xy = np.column_stack((gaze['x'][indices], gaze['y'][indices]))
        worn = np.ones(len(indices), bool)
        if (folder / f'worn {part}.raw').is_file():
            worn_data = _records(folder, 'worn', part)
            if len(worn_data) != len(gaze):
                raise ValueError(f'Inconsistent worn and gaze sample counts for {part}')
            worn = worn_data['worn'][indices] != 0
        blink = _in_events(folder, 'blinks', part, timestamps[use]) | _in_events(folder, 'blinks', part, times[indices])
        result['native_xy'][use] = xy
        result['sample_timestamp_ns'][use] = times[indices]
        result['worn'][use] = worn
        result['blink'][use] = blink
        result['fixation'][use] = _in_events(folder, 'fixations', part, timestamps[use])
        result['valid'][use] = worn & ~blink & np.isfinite(xy).all(axis=1) & ((xy >= 0) & (xy < resolution)).all(axis=1)
    return result


def export_gaze(output, recording, timestamps, resolution):
    from preprocessing.alignment.recording import file_sha256
    recording = Path(recording)
    samples = sample_gaze(recording, timestamps, resolution)
    np.savez_compressed(Path(output) / 'gaze.npz', **samples)
    sources = [p for name in ('gaze', 'worn', 'blinks', 'fixations') for pattern in
               (f'{name}.dtype', f'{name} ps*.raw', f'{name} ps*.time') for p in sorted(recording.glob(pattern))]
    usable = samples['valid']
    return dict(native_resolution=list(resolution), matched_frames=int((samples['sample_timestamp_ns'] >= 0).sum()),
                visible_frames=int(usable.sum()), fixation_frames=int((samples['fixation'] & usable).sum()),
                total_frames=len(usable), maximum_sample_offset_ms=10,
                source_hashes={p.name: file_sha256(p) for p in sources},
                method='Nearest measured sample on original Neon timestamps, no extrapolation. Blink, unworn, off-image and missing samples are hidden.')
