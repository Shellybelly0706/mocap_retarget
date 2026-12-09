# Reusable egocentric pipeline helpers

Reusable data, fitting, alignment and playback modules live in this directory.
The API overview is maintained in [docs/architecture.md](../../docs/architecture.md).
See the [documentation index](../../docs/README.md) for setup and workflow guides.
Workflow entry points live under `tests/`; put `src/` on the Python path for
programmatic use.

`recording.player.RecordingPlayer(scene, hand_annotations_path=None)` opens one
window containing paired MuJoCo/video views, controls and frame-aligned manual
hand annotations.
`recording.hand_semantics.HandSemanticStore` validates the alignment checksum,
maps intervals to Neon and Motive source frames, and prevents overlapping
same-hand intervals. `smplx.cleanup` provides offline, provenance-preserving
cleanup of fitted motion; the runnable entry point is `tests/clean_smplx.py`.
`smplx.semantic_hand.apply_semantic_hand_completion` writes a separate,
provenance-linked, reversible soft-constraint layer for labeled pinch/grasp
frames; `tests/apply_hand_semantics.py` is its runnable entry point.
`markers.gap_filling` proposes confidence-weighted short-gap marker evidence
without replacing measured tracks. `smplx.hand_reconstruction` uses it in a
fixed-body, source-anchored 24-component hand-PCA refinement;
`tests/reconstruct_hands.py` is the runnable experimental entry point.
