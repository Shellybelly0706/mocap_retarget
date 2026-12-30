"""One fixed camera in the measured head frame, solved from reviewed glove pixels."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from common.camera.mount import camera_reference
from common.reporting import stats
from preprocessing.head_markers import head_frames, head_geometry_check, head_tracks, norm


def correspondences(measurements, world_head, observations):
    """Pair reviewed native pixels with unmodified observed XYZ on the same row."""
    frames = {int(frame): i for i, frame in enumerate(measurements.frames)}
    names = list(measurements.raw_names)
    seen, pairs = set(), []
    width, height = measurements.calibration.resolution
    if not isinstance(observations, dict) or not isinstance(observations.get('frames'), list):
        raise ValueError('Optical observations must include a list of frames')
    for sample in observations['frames']:
        if (not isinstance(sample, dict) or not isinstance(sample.get('points'), dict)
                or not sample['points'] or not {'source_frame', 'split'} <= sample.keys()):
            raise ValueError('Each observation needs a source_frame, split and nonempty marker points')
        frame, split = sample['source_frame'], sample['split']
        if type(frame) is not int or frame not in frames or frame in seen or split not in ('fit', 'check'):
            raise ValueError('Use unique aligned native frame IDs and disjoint fit/check sets')
        seen.add(frame)
        row = frames[frame]
        head = world_head[row]
        for name, point in sample['points'].items():
            if names.count(name) != 1:
                raise ValueError(f'Ambiguous or missing raw marker {name}')
            pixel = np.asarray(point, float)
            if pixel.shape != (2,) or not ((pixel >= 0) & (pixel < [width, height])).all():
                raise ValueError(f'Invalid native pixel at frame {frame}')
            xyz = measurements.raw_points[row, names.index(name)]
            local = (xyz - head[:3, 3]) @ head[:3, :3]
            if not np.isfinite(local).all():
                raise ValueError(f'Missing or unsupported marker {name} at frame {frame}')
            pairs.append((frame, split, local, pixel))
    if not pairs:
        raise ValueError('No optical observations')
    ids, splits, xyz, pixels = map(np.asarray, zip(*pairs))
    return ids, splits == 'fit', xyz, pixels


def reviewed_points(measurements, path):
    reviewed = json.loads(Path(path).read_text())
    source_id = json.loads((measurements.recording/'info.json').read_text())['recording_id']
    alignment = json.loads((measurements.session/'alignment.json').read_text())
    if not isinstance(reviewed, dict) or reviewed.get('recording_id') != source_id:
        raise ValueError('Marker observations belong to another Neon recording')
    if reviewed.get('video_sha256') != alignment['sources']['neon_video']['sha256']:
        raise ValueError('Marker observations do not match the source video')
    return reviewed


def observation_path(recording, supplied=None):
    if supplied is not None:
        return Path(supplied)
    recording = Path(recording)
    for folder in ('vision_observations', 'wear_observations'):
        path = recording.parent.parent / folder / (recording.name + '.json')
        if path.is_file():
            return path
    return None


def solve(measurements, observations):
    """Estimate T_head_from_glasses once. Check rows do not enter either optimizer."""
    head = head_tracks(measurements.raw_names, measurements.raw_points)
    world_head, valid = head_frames(head)
    ids, train, xyz, pixels = correspondences(measurements, world_head, observations)
    if train.sum() < 12 or len(np.unique(ids[train])) < 2 or (~train).sum() < 6:
        raise ValueError('Need 12 fit points in at least two frames and six separate check points')
    if np.linalg.svd(xyz[train] - xyz[train].mean(axis=0), compute_uv=False)[1] < .01:
        raise ValueError('Insufficient spatial spread of reviewed glove points')
    c = measurements.calibration
    ok, rv, tv = cv2.solvePnP(xyz[train], pixels[train], c.matrix, c.distortion, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError('Cannot initialize head-local camera from glove points')

    def residual(x, mask):
        return (cv2.projectPoints(xyz[mask], x[:3], x[3:], c.matrix, c.distortion)[0][:, 0]
                - pixels[mask]).ravel()

    fit = least_squares(residual, np.r_[rv.ravel(), tv.ravel()], args=(train,), loss='soft_l1', f_scale=6)
    camera = np.eye(4)
    camera[:3, :3] = Rotation.from_rotvec(fit.x[:3]).as_matrix().T
    camera[:3, 3] = -camera[:3, :3] @ fit.x[3:]
    cad = camera_reference()
    glasses = camera @ np.linalg.inv(cad)
    if (not fit.success or not np.isfinite(glasses).all() or norm(glasses[:3, 3]) > .35
            or ((xyz - camera[:3, 3]) @ camera[:3, :3])[:, 2].min() <= .05):
        raise ValueError('Invalid head-local camera pose. Check glove correspondences')
    errors = norm(residual(fit.x, slice(None)).reshape(-1, 2))
    if not np.isfinite(errors).all() or np.median(errors[train]) > 25 or np.median(errors[~train]) > 30:
        raise ValueError('Vision calibration verification failed. Review native glove correspondences')
    report = dict(method='vision_calibration', T_head_from_glasses=glasses,
                  T_head_from_camera=glasses @ cad, T_glasses_from_camera=cad,
                  total_frames=len(head), valid_head_rows=int(valid.sum()),
                  registration_rows=len(np.unique(ids[train])), reviewed_observations=observations,
                  optical=dict(changed=False, method='Fixed CAD camera and manufacturer optics'),
                  scope='Head-local SQPnP and robust reprojection fit. No glasses markers, IMU or time adjustment.')
    for label, mask in [('fit', train), ('check', ~train)]:
        report[label] = dict(source_frames=np.unique(ids[mask]), native_px=stats(errors[mask]),
                             by_frame_native_px={str(i): stats(errors[ids == i]) for i in np.unique(ids[mask])})
    return report


def preprocess(measurements, path=None):
    path = observation_path(measurements.recording, path)
    if path is None:
        raise ValueError('Missing reviewed glove points. Supply --vision-observations PATH or '
                         'data/<capture>/vision_observations/<take>.json')
    return solve(measurements, reviewed_points(measurements, path))


def reconstruct(measurements, report):
    """Apply the saved constants using only the aligned head triangle."""
    head = head_tracks(measurements.raw_names, measurements.raw_points)
    world_head, valid = head_frames(head)
    glasses = world_head @ report['T_head_from_glasses']
    # Use all valid triangles to check rigidity. Two image frames are a poor geometry baseline.
    warning, report['head_geometry'] = head_geometry_check(head, valid)
    report['head_geometry']['reference'] = 'all valid head rows'
    report['glasses_sha256'] = hashlib.sha256(glasses.tobytes()).hexdigest()
    return dict(calibrated_glasses=glasses, calibrated_camera=glasses @ report['T_glasses_from_camera'],
                head_valid=valid, head_geometry_warning=warning, head_markers=head,
                registration_inlier=np.isin(measurements.frames, report['fit']['source_frames']),
                source_video_frames=measurements.frames, timestamp_ns=measurements.timestamps)


def bind_vision_calibration(measurements, arrays, reports, profile):
    result = reconstruct(measurements, profile)
    for key in ('timestamp_ns', 'source_video_frames'):
        if not np.array_equal(arrays[key], result[key]):
            raise ValueError('Vision calibration and reconstruction use different aligned rows')
    for key in ('calibrated_glasses', 'calibrated_camera'):
        arrays[key] = result[key]
    for key in ('head_valid', 'head_geometry_warning', 'registration_inlier'):
        arrays['wear_' + key] = result[key]  # Existing scene array schema.
    reports['vision_calibration'] = profile
