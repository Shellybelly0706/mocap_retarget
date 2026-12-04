"""Recording-specific AprilTag-anchored IMU world calibration; no head mount."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from utils.neon.camera import load_recording_camera_calibration
from utils.neon.imu import camera_to_imu, sample_native_imu
from utils.neon.imu_calibration import calibrate_initial_imu, inverse_transform
from utils.paths import ASSETS_DIR, BACKGROUND_ASSETS_DIR


def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reconstruct_imu(recording: Path, output: Path, *, library: Path | None = None,
                    calibration_frames: int = 10, tag_size_m: float = .03,
                    cube_calibration: Path | None = None) -> dict:
    """Process every native video frame; retain missing tag positions as NaN."""
    import cv2
    from utils.neon.apriltag import AprilTag52Detector

    recording, output = Path(recording).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    if calibration_frames < 3 or tag_size_m <= 0:
        raise ValueError("Need >=3 calibration frames and a positive detection-boundary size")
    boundary_reference = None
    cube_reference_path = None
    if cube_calibration is not None:
        cube_reference_path = Path(cube_calibration).resolve()
        reference_report = json.loads(cube_reference_path.read_text())
        if reference_report['family'] != 'tagStandard52h13':
            raise ValueError('Cube calibration reference uses a different tag family')
        boundary_reference = reference_report['cube_calibration']['tags']
        if len(boundary_reference) != 4:
            raise ValueError('Cube calibration reference must describe all four IDs')
    info = json.loads((recording / "info.json").read_text())
    serial = str(info["module_serial_number"])
    calibration_path = recording / "calibration.bin"
    calibration = load_recording_camera_calibration(recording)
    if calibration.serial != serial:
        raise ValueError("Recording and factory calibration serials differ")
    stamps = np.fromfile(recording / "Neon Scene Camera v1 ps1.time", dtype="<i8")
    if len(stamps) < calibration_frames or np.any(np.diff(stamps) <= 0):
        raise ValueError("Video timestamps must be strictly increasing")
    sampled = sample_native_imu(recording, stamps)
    reference_path = BACKGROUND_ASSETS_DIR / "test_scene/table_reference.json"
    reference = json.loads(reference_path.read_text())
    # Printed ID 4 orientation: detector corner 1 is the outer front-right
    # table corner; F +X is table +X, F +Y/-Z are table -Y/-Z.
    table_from_tag = np.eye(4)
    table_from_tag[:3, :3] = np.diag([1., -1., -1.])
    table_from_tag[:3, 3] = [-.025, .025, 0.00003]
    global_from_tag = np.asarray(reference["T_global_from_table"]) @ table_from_tag
    r_i_c, t_i_c = camera_to_imu()
    imu_from_camera = np.eye(4)
    imu_from_camera[:3, :3], imu_from_camera[:3, 3] = r_i_c, t_i_c
    camera_from_imu = inverse_transform(imu_from_camera)
    n = len(stamps)
    visual_imu = np.full((n, 4, 4), np.nan)
    visual_camera = np.full_like(visual_imu, np.nan)
    errors, margins = np.full(n, np.nan), np.full(n, np.nan)
    detections = []
    h = tag_size_m / 2
    corners_3d = np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]], dtype=float)
    video_path = recording / "Neon Scene Camera v1 ps1.mp4"
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video_path}")
    if (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) != calibration.resolution:
        raise ValueError("Video size differs from factory calibration")
    with AprilTag52Detector(library) as detector:
        detector_path = detector.path
        for i in range(n):
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Video ended before timestamp row {i}")
            found = detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            detections.append(found)
            tags = [d for d in found if d["id"] == 4 and d["hamming"] == 0 and d["margin"] >= 20]
            if len(tags) == 1:
                d = tags[0]
                image_points = np.asarray(d["corners"], dtype=float)
                ok, rv, tv = cv2.solvePnP(corners_3d, image_points, calibration.matrix,
                                        calibration.distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    r = cv2.Rodrigues(rv)[0]
                    projected = cv2.projectPoints(corners_3d, rv, tv, calibration.matrix, calibration.distortion)[0].reshape(4,2)
                    error = np.sqrt(np.mean(np.sum((projected - image_points)**2, axis=1)))
                    if error <= 1.0 and np.all((corners_3d @ r.T + tv.ravel())[:,2] > 0):
                        camera_from_tag = np.eye(4)
                        camera_from_tag[:3,:3], camera_from_tag[:3,3] = r, tv.ravel()
                        visual_camera[i] = global_from_tag @ inverse_transform(camera_from_tag)
                        visual_imu[i] = visual_camera[i] @ camera_from_imu
                        errors[i], margins[i] = float(error), d["margin"]
            if i % 100 == 0:
                print(f"Decoded {i+1}/{n} video frames", flush=True)
        if capture.read()[0]:
            raise ValueError("Video contains more frames than the source timestamp file")
    capture.release()
    from utils.neon.planar_tracking import track_table_plane
    direct_camera = visual_camera.copy()
    initial_camera_anchors = direct_camera.copy()
    initial_camera_anchors[calibration_frames:] = np.nan
    visual_camera, camera_source, tracking_inliers, tracking_error = track_table_plane(
        video_path, initial_camera_anchors, calibration.matrix, calibration.distortion,
        np.asarray(reference["T_global_from_table"]), detections)
    observed = np.isfinite(visual_camera).all(axis=(1,2))
    visual_imu[:] = np.nan
    visual_imu[observed] = visual_camera[observed] @ camera_from_imu
    from utils.neon.cube_reconstruction import reconstruct_cubes
    cube_edges = np.array([.05, .05, .07, .07])
    cube_poses, cube_raw, cube_valid, cube_errors, cube_corrections, cube_calibration = reconstruct_cubes(
        detections, visual_camera, direct_camera, calibration.matrix,
        calibration.distortion, np.asarray(reference["T_global_from_table"]),
        cube_edges, frame_limit=calibration_frames, boundary_reference=boundary_reference)
    # Only the first requested source frames establish the calibration.
    imu_calibration = calibrate_initial_imu(
        direct_camera, sampled.rotations, imu_from_camera, np.arange(n), stamps,
        frame_limit=calibration_frames)
    initial = imu_calibration.source_video_frames
    world_rotation = imu_calibration.rotation_global_from_native_imu_world
    initial_errors, inliers = imu_calibration.residual_degrees, imu_calibration.inliers
    rotations = world_rotation @ sampled.rotations
    residual = np.full(n, np.nan)
    residual[observed] = np.degrees(Rotation.from_matrix(
        rotations[observed].transpose(0,2,1) @ visual_imu[observed,:3,:3]).magnitude())
    # Vision supplies translation independently of the IMU orientation. Keep
    # that observation even when IMU orientation disagrees; report the discrepancy.
    valid = observed.copy()
    positions = visual_imu[:,:3,3].copy()
    positions[~valid] = np.nan
    initial_position = imu_calibration.initial_imu_position_global_m
    native_dtype = np.dtype(ast.literal_eval((recording / "imu.dtype").read_text())).newbyteorder("<")
    native = np.fromfile(recording / "imu ps1.raw", dtype=native_dtype)
    native_q = np.column_stack([native[f"quaternion_{a}"] for a in 'wxyz']).astype(float)
    norms = np.linalg.norm(native_q, axis=1)
    native_valid = np.isfinite(native_q).all(axis=1) & (norms > .9) & (norms < 1.1)
    native_rotations = np.full((len(native),3,3), np.nan)
    native_rotations[native_valid] = world_rotation @ Rotation.from_quat(native_q[native_valid][:,[1,2,3,0]]).as_matrix()
    native_q_global = np.full_like(native_q,np.nan)
    native_q_global[native_valid] = Rotation.from_matrix(native_rotations[native_valid]).as_quat()[:,[3,0,1,2]]
    sources = [video_path, recording/'Neon Scene Camera v1 ps1.time', recording/'imu ps1.raw',
               recording/'imu.dtype', recording/'info.json', calibration_path, reference_path,
               ASSETS_DIR/'neon/imu_reference.json']
    if cube_reference_path is not None:
        sources.append(cube_reference_path)
    report = {
        "method": "Initial tagStandard52h13 ID4 observations calibrate full SO(3) native-IMU-world to baseline-Motive-world rotation; no head/nose attachment",
        "recording": str(recording), "video_file": str(video_path), "module_serial": serial,
        "family": "tagStandard52h13", "tag_id": 4, "printed_tag_width_m": .05,
        "detection_boundary_width_m": tag_size_m,
        "tag_corner_convention": "Official detector corners (-h,+h),(+h,+h),(+h,-h),(-h,-h); corner 1 extends to physical front-right tabletop corner",
        "T_table_from_tag": table_from_tag.tolist(), "T_global_from_tag": global_from_tag.tolist(),
        "rotation_global_from_native_imu_world": world_rotation.tolist(),
        "initial_imu_position_global_m": initial_position.tolist(),
        "calibration_source_video_frames": initial.tolist(),
        "calibration_source_timestamps_ns": imu_calibration.source_timestamps_ns.tolist(),
        "calibration_module": "utils.neon.imu_calibration",
        "calibration_file": "imu_calibration.json",
        "calibration_inlier_source_video_frames": initial[inliers].tolist(),
        "calibration_residual_degrees": initial_errors.tolist(),
        "calibration_median_residual_degrees": float(np.median(initial_errors[inliers])),
        "video_frames": n, "native_imu_samples": len(native), "native_valid_quaternions": int(native_valid.sum()),
        "tag_pose_frames": int(np.sum(camera_source == 1)), "position_frames": int(valid.sum()),
        "plane_tracked_camera_frames": int(np.sum(camera_source == 2)),
        "plane_relocalized_camera_frames": int(np.sum(camera_source == 3)),
        "table_tag_used_after_initial_calibration": False,
        "initial_calibration_source_frame_limit": calibration_frames,
        "camera_pose_sources": {"0": "missing", "1": "absolute table tag", "2": "RANSAC table-plane optical tracking", "3": "table-plane ORB feature re-localization"},
        "cube_nominal_edge_lengths_m": cube_edges.tolist(),
        "cube_printed_widths_m": [t["estimated_printed_pattern_width_m"] for t in cube_calibration["tags"]],
        "cube_calibration": cube_calibration,
        "cube_scale_reference": str(cube_reference_path) if cube_reference_path else None,
        "cube_pose_frames": {str(i): int(cube_valid[:,i].sum()) for i in range(4)},
        "cube_method": "Each cube tag PnP composed with observed/tracked camera pose; no gap filling or simulation-generated movement",
        "position_coverage": float(valid.mean()),
        "video_span_s": float((int(stamps[-1])-int(stamps[0]))/1e9),
        "reprojection_median_px": float(np.nanmedian(errors[valid])),
        "visual_imu_orientation_residual_median_deg": float(np.nanmedian(residual[valid])),
        "orientation_disagreement_over_15deg_frames": int(np.sum(observed & (residual > 15))),
        "visual_imu_orientation_residual_p95_deg": float(np.nanquantile(residual[valid],.95)),
        "detector_library": detector_path,
        "camera_projection_model": "OpenCV rational 8-coefficient radial/tangential",
        "camera_calibration_source": "recording calibration.bin",
        "visual_tracking_image_space": "rectified with native K; raw tag PnP uses native K and D exactly once",
        "sources": [{"path":str(p),"sha256":source_hash(p)} for p in sources],
        "limitations": ["Initial visual calibration is not independent accuracy validation.",
            "Table reference retains unknown horizontal marker-inset error.",
            "Camera/IMU extrinsics are manufacturer nominal, not re-estimated here.",
            "No IMU translation integration or gap filling; after the initial tag window camera position comes from RANSAC-tracked fixed table-plane features/ORB re-localization, with source flags. Later tag detections do not update the pose.",
            "Full rotation registration uses tag observations independently of the avatar head; later orientation discrepancies are retained, not refitted away.",
            "Table-plane tracking assumes masked surface features are stationary and may drift after initialization; no later table-tag reanchoring is performed.",
            "Cube tag scale is calibrated assuming the known initial setting has all cubes resting on the table; white face width is not used as code-pattern width. Raw poses and penetration corrections are retained.",
            "Native timestamps/source IDs remain unchanged; IMU orientations are SLERP-sampled at video timestamps with 50 ms maximum gap."],
    }
    heldout = observed & np.isfinite(direct_camera).all(axis=(1,2)) & (np.arange(n) >= calibration_frames)
    if heldout.any():
        position_delta = np.linalg.norm(visual_camera[heldout,:3,3] - direct_camera[heldout,:3,3], axis=1)
        visual_direct_imu = direct_camera[heldout] @ camera_from_imu
        orientation_delta = np.degrees(Rotation.from_matrix(rotations[heldout].transpose(0,2,1) @ visual_direct_imu[:,:3,:3]).magnitude())
        report['heldout_table_tag_diagnostics_only'] = {
            'frames': int(heldout.sum()),
            'camera_position_difference_median_m': float(np.median(position_delta)),
            'camera_position_difference_p95_m': float(np.quantile(position_delta,.95)),
            'imu_orientation_difference_median_deg': float(np.median(orientation_delta)),
            'imu_orientation_difference_p95_deg': float(np.quantile(orientation_delta,.95)),
            'used_to_update_pose': False,
        }
    output.mkdir(parents=True)
    imu_calibration.save(output / "imu_calibration.json")
    np.savez_compressed(output/'imu_reconstruction.npz', video_source_frame=np.arange(n),
        video_timestamp_ns=stamps, imu_position_global_m=positions, imu_rotation_global=rotations,
        visual_camera_global=visual_camera, direct_tag_camera_global=direct_camera,
        camera_pose_source=camera_source, tracking_inlier_count=tracking_inliers,
        tracking_median_reprojection_px=tracking_error,
        cube_pose_global=cube_poses, cube_pose_global_raw=cube_raw,
        cube_penetration_correction_m=cube_corrections,
        cube_position_valid=cube_valid, cube_reprojection_error_px=cube_errors,
        visual_imu_global=visual_imu, position_valid=valid,
        reprojection_error_px=errors, orientation_residual_degrees=residual,
        orientation_consistent=observed & (residual <= 15),
        initial_imu_position_global_m=initial_position,
        rotation_global_from_native_imu_world=world_rotation,
        imu_source_left=sampled.source_left, imu_source_right=sampled.source_right,
        native_source_index=np.arange(len(native)), native_timestamp_ns=native['timestamp_ns'],
        native_rotation_global=native_rotations, native_quaternion_global_wxyz=native_q_global,
        native_orientation_valid=native_valid,
        native_gyro_xyz=np.column_stack([native[f'gyro_{a}'] for a in 'xyz']),
        native_accel_xyz=np.column_stack([native[f'accel_{a}'] for a in 'xyz']))
    (output/'calibration.json').write_text(json.dumps(report,indent=2)+'\n')
    (output/'tag_detections.json').write_text(json.dumps(detections)+'\n')
    quats = Rotation.from_matrix(rotations).as_quat()[:,[3,0,1,2]]
    with (output/'imu_world_video.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['video_source_frame','timestamp_ns','position_valid','x_m','y_m','z_m','qw','qx','qy','qz','reprojection_error_px'])
        for i in range(n): w.writerow([i,int(stamps[i]),int(valid[i]),*positions[i],*quats[i],errors[i]])
    with (output/'cube_world_video.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['video_source_frame','timestamp_ns','cube_tag_id','pose_valid','camera_pose_source','x_m','y_m','z_m','qw','qx','qy','qz','raw_x_m','raw_y_m','raw_z_m','support_correction_m','reprojection_error_px'])
        for i in range(n):
            for tag in range(4):
                pose=cube_poses[i,tag]
                q=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]] if cube_valid[i,tag] else [float('nan')]*4
                w.writerow([i,int(stamps[i]),tag,int(cube_valid[i,tag]),int(camera_source[i]),*pose[:3,3],*q,*cube_raw[i,tag,:3,3],cube_corrections[i,tag],cube_errors[i,tag]])
    with (output/'imu_world_native.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['native_source_index','timestamp_ns','orientation_valid','qw','qx','qy','qz'])
        for i in range(len(native)):w.writerow([i,int(native['timestamp_ns'][i]),int(native_valid[i]),*native_q_global[i]])
    return report
