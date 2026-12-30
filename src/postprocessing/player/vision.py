"""Bind the one calibrated trajectory used by both replay players."""
import numpy as np

from pipeline.vision_profile import load_profile

LABEL = 'vision_calibration'


def attach_profile(scene, camera_pose, profile):
    """Keep archived diagnostic arrays out of the replay camera path."""
    if camera_pose not in (None, LABEL):
        scene.z.close()
        raise ValueError(f'Only {LABEL} is supported for replay')
    try:
        if LABEL not in scene.report:
            raise ValueError('Replay requires a scene reconstructed with vision_calibration')
        scene.vision = dict(camera=scene.z['calibrated_camera'], glasses=scene.z['calibrated_glasses'],
                            valid=scene.z['wear_head_valid'], geometry_warning=scene.z['wear_head_geometry_warning'])
        if profile is not None:
            requested = load_profile(scene.report['recording'], scene.z, profile)
            for key, saved in scene.vision.items():
                if not np.array_equal(requested[key], saved, equal_nan=True):
                    raise ValueError(f'Requested {key} trajectory differs from the saved vision calibration')
    except (OSError, KeyError, ValueError):
        scene.z.close()
        raise
    scene.mode = LABEL
    scene.camera_modes = [LABEL]


def vision_status(scene, index):
    if not scene.vision['valid'][index]:
        return 'Head markers missing or inconsistent. Camera unavailable.'
    lens = 'image-aligned glasses, nominal CAD optics'
    if scene.vision['geometry_warning'][index]:
        return 'Low confidence. Head marker spacing changed by over 4 mm. ' + lens
    return 'Estimated from head markers with per-recording registration and ' + lens
