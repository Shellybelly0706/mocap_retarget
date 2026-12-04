"""Read-only native quaternion / gyro consistency checks; never playback inputs."""
from pathlib import Path
import ast
import csv
import json
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .workflow import _summary,_write_json


def integrate_body_gyro(timestamps_ns,gyro_deg_s,initial_rotation):
    """Diagnostic SO(3) integration of body angular velocity, not position.

    Rates are deg/s per the Neon recording format. No bias fit, head correction
    or visual pose update is applied. Accumulated gyro drift remains possible.
    """
    times=np.asarray(timestamps_ns,np.int64);gyro=np.asarray(gyro_deg_s,float)
    if gyro.shape!=(len(times),3) or np.any(np.diff(times)<=0) or not np.isfinite(gyro).all():
        raise ValueError('Invalid native gyro sequence')
    rotations=np.empty((len(times),3,3));rotations[0]=initial_rotation
    for i,dt in enumerate(np.diff(times)/1e9,1):
        omega=np.deg2rad((gyro[i-1]+gyro[i])/2)
        rotations[i]=rotations[i-1]@Rotation.from_rotvec(omega*dt).as_matrix()
    return rotations


def diagnose_imu(directory):
    """Compare a frozen-initialized gyro trajectory with native fused quaternions.

    Both are checked against measured head-marker directions; no table-tag
    observations after initialization are read. Nothing updates reconstruction.
    """
    from utils.recording.session import load_session
    from utils.recording.head_marker_semantics import associate_head_markers
    directory=Path(directory).resolve();report=json.loads((directory/'report.json').read_text())
    old=json.loads((Path(report['result'])/'calibration.json').read_text());recording=Path(old['recording'])
    raw=np.fromfile(recording/'imu ps1.raw',dtype=np.dtype(ast.literal_eval((recording/'imu.dtype').read_text())).newbyteorder('<'))
    times=np.asarray(raw['timestamp_ns'],np.int64)
    rates=np.column_stack([raw['gyro_'+axis] for axis in 'xyz'])
    quaternions=np.column_stack([raw['quaternion_'+axis] for axis in 'wxyz'])
    native=Rotation.from_quat(quaternions[:,[1,2,3,0]]).as_matrix()
    integrated=integrate_body_gyro(times,rates,native[0])
    with np.load(directory/'real2sim_poses.npz',allow_pickle=False) as archive:
        stamps=archive['timestamp_ns'];fused=archive['world_imu'][:,:3,:3];frames=archive['source_video_frames']
    epoch=int(times[0]);gyro=Slerp((times-epoch)/1e9,Rotation.from_matrix(integrated))((stamps-epoch)/1e9).as_matrix()
    # Align once at the first simultaneous source row. Never refit later.
    gyro=(fused[0]@gyro[0].T)@gyro
    session=load_session(Path(report['session']));semantics=associate_head_markers(session.marker_names,session.markers,fused)
    offsets=np.asarray(report['calibration']['marker_offsets_in_imu_m'],float)
    fused_errors=[];gyro_errors=[]
    for i in range(len(stamps)):
        errors={'fused':[],'gyro':[]}
        for a in range(3):
            for b in range(a+1,3):
                local=offsets[b]-offsets[a];measured=semantics.positions[i,b]-semantics.positions[i,a]
                if not np.isfinite(local).all() or not np.isfinite(measured).all():continue
                for key,rotation in [('fused',fused[i]),('gyro',gyro[i])]:
                    predicted=rotation@local
                    cosine=np.dot(predicted,measured)/(np.linalg.norm(predicted)*np.linalg.norm(measured))
                    errors[key].append(float(np.degrees(np.arccos(np.clip(cosine,-1,1)))))
        fused_errors.append(float(np.median(errors['fused'])) if errors['fused'] else np.nan)
        gyro_errors.append(float(np.median(errors['gyro'])) if errors['gyro'] else np.nan)
    difference=np.degrees(Rotation.from_matrix(fused.transpose(0,2,1)@gyro).magnitude())
    limit=report['calibration']['calibration_paired_frame_limit'];held=np.arange(len(stamps))>=limit
    result=dict(method='Read-only gyro angular propagation versus native fused orientation; same initial world orientation',
        quaternion_head_direction_deg=_summary(np.asarray(fused_errors)[held]),
        gyro_head_direction_deg=_summary(np.asarray(gyro_errors)[held]),
        quaternion_vs_gyro_deg=_summary(difference[held]),
        imu_sample_count=len(raw),imu_maximum_interval_ms=float(np.diff(times).max()/1e6),
        imu_intervals_over_50ms=int(np.sum(np.diff(times)>50_000_000)),
        playback_orientation_changed=False,timestamp_pairing_changed=False,
        interpretation='Lower gyro error suggests time-varying corrections in the supplied fused quaternions contribute to disagreement; it does not prove a magnetic cause or establish gyro-only ground truth.',
        limitations=['Gyro integration accumulates bias and is diagnostic only. It never replaces native playback quaternions.',
                     'Head-marker direction is a redundant motion check, not an independently surveyed camera extrinsic.',
                     'Clock agreement, marker motion and factory-axis/extrinsic assumptions remain possible error sources.'],
        manufacturer_sources=['https://docs.pupil-labs.com/neon/data-collection/data-format/',
                              'https://docs.pupil-labs.com/neon/data-collection/data-streams/',
                              'https://docs.pupil-labs.com/neon/data-collection/calibrating-the-imu/'])
    _write_json(directory/'imu_diagnostics.json',result)
    with (directory/'imu_diagnostics.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['source_video_frame','timestamp_ns','fused_head_direction_deg','gyro_head_direction_deg','quaternion_vs_gyro_deg'])
        writer.writerows(zip(frames,stamps,fused_errors,gyro_errors,difference))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,4));seconds=(stamps-stamps[0])/1e9
    ax.plot(seconds,fused_errors,label='Native fused quaternion vs measured head direction')
    ax.plot(seconds,gyro_errors,label='Gyro propagation vs measured head direction (diagnostic only)')
    ax.set(xlabel='Aligned time (s)',ylabel='Direction disagreement (deg)');ax.legend(fontsize=8);ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(directory/'imu_diagnostics.png',dpi=150);plt.close(fig)
    index=directory/'index.html'
    if index.exists():
        page=index.read_text().split('<!-- imu diagnostics -->')[0]
        block=f"""<!-- imu diagnostics --><h2>Read-only IMU consistency check</h2>
<p>Native fused-quaternion vs measured head direction: {result['quaternion_head_direction_deg']['median']:.2f} degrees median.
Gyro propagation (diagnostic only): {result['gyro_head_direction_deg']['median']:.2f} degrees.
Neither playback orientation nor timestamp pairing was changed. No IMU intervals exceed 50 ms: {result['imu_intervals_over_50ms']==0}.</p>
<img src="imu_diagnostics.png"><p><a href="imu_diagnostics.json">IMU diagnostic report and limitations</a></p>"""
        index.write_text(page+block)
    return result
