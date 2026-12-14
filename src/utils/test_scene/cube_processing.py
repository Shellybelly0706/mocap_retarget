"""Shared mounted-scene object processing for raw runs and cache rebuilds."""
from dataclasses import asdict
import hashlib
from pathlib import Path
import numpy as np

from utils.test_scene.cube_tracking import reconstruct_tracks, CubeTrackingSettings, STATE_NAMES
from utils.test_scene.smoothing import observation_mask
from utils.neon.real2sim.projection import RectifiedView


def tracking_layer(arrays, detections, calibration, table, edges, settings=None):
    """Produce the object layer from observations; never edit a camera/input array."""
    cfg = settings or CubeTrackingSettings()
    timestamps = arrays['timestamp_ns']
    if len(detections) != len(timestamps):
        raise ValueError('Detector observations and source timeline differ')
    if 'cube_initial_pose' not in arrays:
        raise ValueError('Image cube tracking needs an explicit initial layout')
    view = RectifiedView(calibration)
    quads = np.full((len(detections),4,4,2),np.nan)
    for i, found in enumerate(detections):
        for item in found:
            if item['id'] in range(4):
                quads[i,item['id']] = view.pixels(item['corners'])
    observations = dict(visual_cube_valid=arrays['mocap_cube_valid'],
        visual_cube_raw=arrays['mocap_cube_raw'],cube_rgb_sources=arrays['mocap_cube_rgb_sources'])
    valid = observation_mask(observations,detections,calibration.resolution,visual=True)
    camera = arrays['mocap_camera']
    camera_hash = hashlib.sha256(camera.tobytes()).hexdigest()
    readonly_camera = camera.view()
    readonly_camera.flags.writeable = False
    poses,states,evidence,events = reconstruct_tracks(
        (timestamps-timestamps[0])/1e9,arrays['mocap_cube_raw'],valid,quads,
        readonly_camera,view.matrix,table,np.asarray(edges),arrays['cube_initial_pose'],cfg)
    if hashlib.sha256(camera.tobytes()).hexdigest()!=camera_hash:
        raise RuntimeError('Object processing changed the ground-truth camera')
    additions = dict(mocap_cube_tracking=poses,mocap_cube_tracking_state=states)
    additions.update({'cube_tracking_'+key:value for key,value in evidence.items()})
    report = dict(
        method='Fixed mocap camera + leave-one-out cube-image motion + rigid object pose filtering; no hand/contact mask',
        settings=asdict(cfg),states=STATE_NAMES,events=events,
        source_tracker_sha256=hashlib.sha256(Path(__file__).with_name('cube_tracking.py').read_bytes()).hexdigest(),
        camera_ground_truth='Mocap camera preserved exactly; no camera smoothing, correction, time shift, intrinsic/extrinsic optimization or visual replacement',
        camera_array_sha256=camera_hash,hand_data_used=False,contact_mask_used=False,
        image_reference='At least two agreeing other cube tags; homography is image motion evidence only, never a camera pose or world-coordinate correction',
        initial_pose_policy='Supplied initial world poses are priors until sustained image motion is observed; missing references remain explicitly held/uncertain',
        placement_policy='Image-stationary support fit with fixed camera, limited initial height discrepancy and image residual; no later grid snapping or forced drop of quiet airborne objects',
        latency='Eight-frame visual reference and four-frame confirmation; 60 ms source-time pose regularization. No timestamp shifts.',
        validation_scope='Startup stability is an estimator property, not independent metric accuracy. Camera/table projection validation is retained.',
        limitations=['Sequential placement task with a majority of visible reference cubes stationary.',
                    'Two agreeing reference tags are required; occlusion or simultaneous multi-object motion can remain uncertain.',
                    'Initial poses, support and held gaps are estimates/priors.',
                    'Object processing does not correct camera-to-image/table disagreement.'])
    return additions,report


def mocap_cube_layer(arrays, *, tracking=True, contact=False, layout=True, smooth=False, filtered=None):
    """One layer-selection policy shared by interactive and exported comparisons."""
    if tracking and 'mocap_cube_tracking' in arrays:
        return arrays['mocap_cube_tracking'],'image-evidence cube tracking'
    key='mocap_cube_contact_'+('smoothed' if smooth else 'raw')
    if contact and key in arrays:
        return arrays[key],'legacy contact estimate'
    if layout and 'mocap_cube_layout' in arrays:
        from utils.test_scene.cube_layout import seed_legacy_tracks
        return seed_legacy_tracks(arrays['mocap_cube'],arrays['mocap_cube_valid'],arrays['mocap_cube_layout'][0]),'initial seed + observation holds'
    source=filtered if smooth and filtered is not None else arrays
    return source['mocap_cube'],'cube observations and holds'
