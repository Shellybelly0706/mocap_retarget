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
                self.assertEqual(refine.kwargs['glass_result'], (session, arrays))
                self.assertEqual(refine.kwargs['warm_start'], root/'body/smplx_fit.npz')
                shape = body.call_args_list[2]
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
