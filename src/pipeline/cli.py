"""Select recordings for the reconstruction and visualization entrypoints."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from common.paths import ASSETS_DIR, DATA_DIR, CUBE_PLACING_DIR


def recording_paths(recording_id, data=DATA_DIR):
    match = re.fullmatch(r'([0-9]{4}|[0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2})/([1-9][0-9]*)', recording_id)
    if match is None:
        raise ValueError('Use a recording ID like 1210/3 (capture date and take)')
    day, take = match.groups()
    root = data / day
    recording = root / 'Neon' / take
    motive = root / 'mocap' / 'csv' / f'{take}.csv'
    if not recording.is_dir():
        raise ValueError(f'No Neon recording at {recording}')
    return recording.resolve(), motive.resolve(), root / 'reconstruction'


def paired_c3d(motive):
    """Find the matching export by the original Motive take name, even for renamed CSVs."""
    with motive.open(encoding='utf-8-sig', newline='') as stream:
        fields = next(csv.reader(stream), [])
    name = dict(zip(fields[::2], fields[1::2])).get('Take Name')
    if name and Path(name).name == name:
        candidate = motive.parent.parent / 'c3d' / f'{name}.c3d'
        if candidate.is_file():
            return candidate
    return None


def select_result(recording, folder, requested=None, camera_pose=None):
    from zipfile import ZipFile

    if camera_pose not in (None, 'vision_calibration'):
        raise ValueError('Replay supports only vision_calibration')

    def matching(scene):
        if ((scene/'INCOMPLETE').exists() or (scene.parent/'INCOMPLETE').exists()
                or not (scene/'poses.npz').is_file() or not (scene/'report.json').is_file()):
            return False
        report = json.loads((scene/'report.json').read_text())
        if Path(report['recording']).resolve() != recording:
            return False
        if 'vision_calibration' not in report:
            return False
        with ZipFile(scene/'poses.npz') as arrays:
            required = {'calibrated_camera.npy', 'calibrated_glasses.npy', 'wear_head_valid.npy',
                        'wear_head_geometry_warning.npy'}
            if report.get('pipeline_kind') != 'recording':
                required.update(('mocap_cube_tracking.npy', 'mocap_cube_tracking_state.npy'))
            return required.issubset(arrays.namelist())

    if requested is not None:
        scene = requested / 'scene' if (requested/'scene').is_dir() else requested
        if not matching(scene):
            raise ValueError(f'{requested} has no completed vision_calibration scene for this recording')
        return scene.resolve()
    candidates = [p.parent for pattern in ('*/scene/report.json', '*/report.json') for p in folder.glob(pattern)]
    matches = [scene for scene in candidates if matching(scene)]
    if not matches:
        raise ValueError(f'No completed vision_calibration result for {recording}. Reconstruct this recording first.')
    return max(matches, key=lambda p: ((p/'report.json').stat().st_mtime_ns, p.name)).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    reconstruct = commands.add_parser('reconstruct', help='run all three pipeline stages')
    visualize = commands.add_parser('visualize', help='open a completed scene')
    for cmd in (reconstruct, visualize):
        cmd.add_argument('recording', nargs='?', help='recording ID such as 1210/3')
        cmd.add_argument('--list', action='store_true', help='list available recording IDs')
    reconstruct.add_argument('--pipeline', choices=('recording', 'table-cubes-demo'), default='recording',
                             help='general camera/body/hands, or the explicit four-cube demo')
    reconstruct.add_argument('--background', choices=('none', 'table'),
                             help='optional measured static table for general recording playback')
    reconstruct.add_argument('--scene-asset', type=Path, help='assembled static environment under assets/scenes')
    reconstruct.add_argument('--target-layout', type=Path, help='declared initial cube layout')
    reconstruct.add_argument('--output', type=Path, help='fresh output folder')
    reconstruct.add_argument('--kalman-fusion', action=argparse.BooleanOptionalAction, default=None,
                             help='save offline Kalman diagnostics (enabled for registered 1210 takes)')
    reconstruct.add_argument('--resume-fit', action='store_true',
                             help='reuse completed, verified fit stages in an interrupted --output directory')
    reconstruct.add_argument('--no-render', action='store_true', help='skip comparison movie export')
    reconstruct.add_argument('--timezone', default='Europe/Berlin')
    body = reconstruct.add_mutually_exclusive_group()
    body.add_argument('--vision-calibration', action='store_true',
                      help='only preprocess this take into an independent head/glasses calibration')
    reconstruct.add_argument('--vision-observations', type=Path, help='override the reviewed glove pixels for this take')
    body.add_argument('--camera-only', action='store_true', help='skip body and head fitting')
    body.add_argument('--body-mesh', type=Path, help='reuse an aligned fitted body mesh')
    body.add_argument('--c3d', type=Path, help='fit the body from this C3D')
    hands = reconstruct.add_mutually_exclusive_group()
    hands.add_argument('--no-hands', action='store_true', help='skip the registered hand fit')
    hands.add_argument('--hand-layout', type=Path, help='fit the hands using this layout after the C3D body fit')
    reconstruct.add_argument('--device', default='auto', help='SMPL-X device, such as auto, cpu or cuda')
    visualize.add_argument('--result', type=Path, help='pick an explicit run or scene folder for the recording')
    visualize.add_argument('--camera-pose', choices=('vision_calibration',))
    visualize.add_argument('--vision-profile', type=Path, help='explicit vision calibration directory')
    visualize.add_argument('--scene-asset', type=Path, help='select a scene descriptor when refreshing an existing result')
    review = visualize.add_mutually_exclusive_group()
    review.add_argument('--record-player', type=Path, metavar='MP4', help='record the full player window on the saved timeline')
    review.add_argument('--check-fit', action='store_true', help='verify the saved fit profile and print measured marker errors without opening the player')
    review.add_argument('--refresh-scene', action='store_true', help='rebuild scene metadata and comparison movie from saved poses, then exit')
    visualize.add_argument('--frame', type=int, default=0)
    args = parser.parse_args()

    if args.list:
        for path in sorted(DATA_DIR.glob('*/Neon/*')):
            if path.is_dir() and path.name.isdigit():
                day = path.parent.parent
                paired = (day/'mocap'/'csv'/f'{path.name}.csv').is_file()
                if args.command == 'visualize' or paired:
                    print(f'{day.name}/{path.name}')
        return
    if args.recording is None:
        parser.error('specify a recording ID such as 1210/3 or use --list')
    try:
        recording, motive, folder = recording_paths(args.recording)
        if args.command == 'visualize':
            if args.vision_profile and (args.refresh_scene or args.check_fit):
                raise ValueError('A standalone profile applies to playback only. Fit checks use the saved scene.')
            if args.scene_asset and not args.refresh_scene:
                raise ValueError('--scene-asset during playback requires --refresh-scene')
            scene = select_result(recording, folder, args.result, args.camera_pose)
        else:
            if not motive.is_file():
                raise ValueError(f'The selected take has no paired Motive CSV at {motive}')
            if args.resume_fit and (not args.output or args.vision_calibration or args.camera_only or args.body_mesh):
                raise ValueError('--resume-fit requires --output and a fresh C3D refinement')
            if args.vision_calibration:
                from pipeline.vision_profile import profile_root, run_vision_calibration
                stamp = datetime.now(ZoneInfo(args.timezone)).strftime('%Y%m%d-%H%M%S-%f')
                output = args.output or profile_root(recording) / stamp
                summary = run_vision_calibration(motive, recording, output, args.vision_observations, args.timezone)
                print(json.dumps(summary, indent=2))
                return
            layout = args.target_layout
            setting = json.loads((ASSETS_DIR / 'recordings.json').read_text()).get(args.recording, {})
            if args.kalman_fusion is None:
                args.kalman_fusion = setting.get('kalman_fusion', False)
            if args.pipeline == 'recording' and args.scene_asset is None and args.background is None:
                args.background = setting.get('background')
                if 'scene_asset' in setting:
                    args.scene_asset = ASSETS_DIR / setting['scene_asset']
            args.background = args.background or 'none'
            if args.pipeline == 'table-cubes-demo' and args.scene_asset is not None:
                raise ValueError('--scene-asset belongs to the general recording pipeline')
            if args.pipeline == 'recording' and layout is not None:
                raise ValueError('--target-layout requires --pipeline table-cubes-demo')
            if args.pipeline == 'table-cubes-demo' and layout is None and args.recording == '1210/3':
                layout = CUBE_PLACING_DIR / 'neon3_targets.json'
            if args.pipeline == 'table-cubes-demo' and layout is None:
                raise ValueError('Supply --target-layout for this demo take')
            if args.c3d is None and args.body_mesh is None and not args.camera_only:
                args.c3d = paired_c3d(motive)
                if args.c3d is None:
                    print('No matching C3D found for this Motive take. Exporting camera-only replay. '
                          'Supply --c3d to fit the body and head.', flush=True)
            if args.resume_fit and not args.c3d:
                raise ValueError('Resuming requires the same paired C3D')
            if args.c3d and args.hand_layout is None and not args.no_hands and 'hand_layout' in setting:
                args.hand_layout = ASSETS_DIR / setting['hand_layout']
            if args.hand_layout and not args.c3d:
                raise ValueError('--hand-layout requires a paired C3D or --c3d')
            if args.vision_observations:
                args.vision_observations = args.vision_observations.resolve()
            for path in (layout, args.vision_observations, args.c3d, args.hand_layout, args.body_mesh, args.scene_asset):
                if path is not None and not path.is_file():
                    raise ValueError(f'Input file does not exist: {path}')
    except ValueError as exc:
        parser.error(str(exc))

    if args.command == 'visualize':
        if args.check_fit:
            from postprocessing.analysis.fit_review import check_fit
            review_result = check_fit(scene)
            print(json.dumps(review_result, indent=2))
            if not all(review_result['checks'].values()):
                raise SystemExit(1)
            return
        if args.refresh_scene:
            from postprocessing.recording import refresh_scene
            refresh_scene(scene, args.scene_asset)
            return
        if args.record_player:
            from postprocessing.player.record_window import record_player
            from postprocessing.player.scene import player_class_for
            record_player(scene, args.record_player, player_class_for(scene), args.frame, args.camera_pose, args.vision_profile)
            return
        from postprocessing.player.scene import play
        print(f'Opening {scene}', flush=True)
        play(scene, args.frame, args.camera_pose, args.vision_profile)
    else:
        if args.pipeline == 'table-cubes-demo':
            from pipeline.demos.table_cubes import run_raw_scene as run
        else:
            from pipeline.recording import run_raw_recording as run
        stamp = datetime.now(ZoneInfo(args.timezone)).strftime('%Y-%m-%d_%H-%M-%S_%Z')
        output = args.output or folder / f'neon_{recording.name}_{stamp}'
        print(f'Reconstructing {args.recording} in {output}', flush=True)
        context = {'background': args.background, 'scene_asset': args.scene_asset} if args.pipeline == 'recording' else {}
        summary = run(motive, recording, output, layout, timezone=args.timezone,
            kalman_fusion=args.kalman_fusion, render=not args.no_render, body_mesh=args.body_mesh,
            c3d=args.c3d, hand_layout=args.hand_layout, device=args.device, resume_fit=args.resume_fit,
            vision_observations=args.vision_observations, **context)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
