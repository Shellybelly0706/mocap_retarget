"""A fresh fit must refine the head before its result goes into the hand fit."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from pipeline.fitting import _fit_body


class StandardFitTests(unittest.TestCase):
    def test_refined_head_is_used_with_and_without_hand_fit(self):
        for layout in (None, Path('layout.json')):
            with self.subTest(layout=layout), patch('reconstruction.smplx.aligned.fit_aligned_body') as body, \
                    patch('reconstruction.smplx.aligned_hands.reconstruct_aligned_hands') as hands, \
                    patch('pipeline.fitting.eye_alignment'), patch('common.reporting.write_json'):
                root = Path('result')
                session, source = root/'aligned', Path('recording.c3d')
                arrays = {}
                mesh = _fit_body(session, source, root, 'cpu', layout, arrays)
                self.assertEqual(body.call_count, 3)
                refine = body.call_args_list[1]
                self.assertEqual(refine.args, (session, source, root/'body_glasses'))
                self.assertIs(refine.kwargs['glass_result'], arrays)
                self.assertEqual(refine.kwargs['warm_start'], root/'body/smplx_fit.npz')
                shape = body.call_args_list[2]
                self.assertIs(shape.kwargs['glass_result'], arrays)
                self.assertEqual(shape.kwargs['warm_start'], root/'body_glasses/smplx_fit.npz')
                self.assertTrue(shape.kwargs['settings'].fit_shape)
                self.assertEqual(shape.kwargs['settings'].calibration_frames, 24)
                self.assertEqual(shape.kwargs['settings'].marker_calibration_rounds, 1)
                if layout:
                    hands.assert_called_once_with(root/'body_shape', source, layout, root/'hands', device='cpu')
                self.assertEqual(mesh, root/('hands' if layout else 'body_shape')/'body_global.npz')

    def test_quality_report_uses_only_observed_samples_per_hand(self):
        import numpy as np
        from postprocessing.analysis.fit_review import marker_errors
        actual = np.zeros((2, 2, 3))
        predicted = actual.copy()
        predicted[:, :, 0] = [[.01, .04], [1., .06]]
        fit = dict(staged_hand_model_marker_positions=predicted, staged_hand_observed_positions=actual,
                   staged_hand_observed_valid=np.array([[True, True], [False, True]]),
                   staged_hand_marker_semantics=np.array(['LThumb', 'RThumb']))
        summary = marker_errors(fit)
        self.assertEqual(summary['left']['samples'], 1)
        self.assertEqual(summary['left']['p95_mm'], 10.)
        self.assertEqual(summary['right']['median_mm'], 50.)

    def test_resume_rejects_partial_stage_and_changed_glasses(self):
        import hashlib
        import json
        import tempfile
        import numpy as np
        from pipeline.fitting import _verified_stages, validate_resume

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'INCOMPLETE').touch()
            timeline = dict(timestamp_ns=np.arange(4), source_video_frames=np.arange(4) + 10)
            arrays = dict(timeline, calibrated_glasses=np.tile(np.eye(4), (4, 1, 1)))
            info = dict(fit_completed=True, alignment_sha256='a', source_sha256='b',
                        model_sha256='c', vposer_checkpoint_sha256='d')
            for name in ('body', 'body_glasses'):
                stage = root/name
                stage.mkdir()
                if name == 'body_glasses':
                    info['glass_head_supervision'] = dict(trajectory='calibrated_glasses',
                        glasses_sha256=hashlib.sha256(arrays['calibrated_glasses'].tobytes()).hexdigest())
                (stage/'fitting_report.json').write_text(json.dumps(info))
                for file in ('smplx_fit.npz', 'body_global.npz'):
                    np.savez(stage/file, **timeline)
            self.assertEqual(_verified_stages(root, arrays, None), {'body', 'body_glasses'})
            arrays['calibrated_glasses'][2, 0, 3] += .005
            with self.assertRaisesRegex(ValueError, 'targets changed'):
                _verified_stages(root, arrays, None)
            (root/'body_glasses/INCOMPLETE').touch()
            with self.assertRaisesRegex(ValueError, 'incomplete or out-of-order'):
                validate_resume(root, None, None, None, 'Europe/Berlin')
