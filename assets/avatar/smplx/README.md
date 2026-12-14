# Required 1210 SMPL-X assets

This branch tracks only the neutral model and the two layouts used by the mounted
Neon pipeline. Run `git lfs pull` after cloning to materialize
`SMPLX_NEUTRAL.npz` (108,752,058 bytes; SHA-256
`376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992`).
It is the same user-supplied licensed model previously tracked on `chi`, restored
from the existing local Git LFS object; no new model conversion is involved.
SMPL-X retains its upstream license: https://smpl-x.is.tue.mpg.de/.

- `marker_layout/Zixuan_upper_25/marker_layout.json` supplies known anatomical
  surface seeds to the initial body fit. `fit_aligned_body` replaces its head
  constraints with the current capture's constraints; it does not transfer the
  previous participant's fitted hairline.
- `marker_layout/Wen_1210_hand_review/marker_layout.json` supplies the reviewed
  1210 hand identities and nominal surface seeds to the staged hand fitter.

VPoser v2 config/checkpoint files remain under ignored
`data/priors/vposer/V02_05`. Copy the supplied directory separately or obtain
licensed weights from the official SMPL-X download page. Raw recordings, results
and platform-specific AprilTag binaries also remain under ignored `data/`.
See [the workflow guide](../../../docs/mounted_neon.md#required-files-on-another-computer).
