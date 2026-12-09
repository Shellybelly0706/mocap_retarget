# SMPL-X model and layout assets

`SMPLX_NEUTRAL.npz` is the supported model for GPU fitting and default playback.
The fitter fixes zero shape coefficients (neutral mean) unless `--fit-shape`
is supplied. Existing male/female NPZ/PKL exports and original model archives
are retained as user-provided licensed assets; the pipeline uses the official
NPZ representation and does not unpickle Chumpy models.

Large model files use Git LFS. Run `git lfs pull` after cloning and obtain the
appropriate upstream license. Additional VPoser v2 weights belong under ignored
`data/priors/vposer/V02_05`, not in this asset directory. See the root
[README](../../../README.md#setup) and [environment guide](../../../docs/environment.md).

`marker_layout/Zixuan_upper_25/` is the current 1126 upper-body layout. It uses
the verified crown/right-scalp/central-hairline head placement. Older layouts
and backups remain reference assets; original provenance paths are historical
metadata and are never imported or required on disk. New layout initialization
copies exact labels only from an explicitly provided reference layout; unknown
vertices remain null. Fourteen custom hand tracks are still unmapped.

Solver-specific model conversions, priors and the former native solver archive
have been removed from the tracked tree. Their local originals are preserved
under ignored `data/archive/retired_solver_assets/`; they are not dependencies
of fitting or visualization. Saved parameter results remain usable.

```bash
conda activate mocap_torch
python tests/fit_smplx.py --device cuda --check-only
python tests/visualize_recording.py data/1126/3align_frame/recording_1 \
  --smplx-result data/1126/5hand_refine/optimization_based/recording_1/pca_refined_hand_absolute_hinge/staged_hand_fit.npz
```

SMPL-X and VPoser retain their upstream licensing and citation requirements.
