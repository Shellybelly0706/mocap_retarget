#!/usr/bin/env python
"""Run the retained MoSh++ SMPL-X fitter for an explicitly selected C3D take."""

from __future__ import print_function

import argparse
import hashlib
import json
from pathlib import Path

import ezc3d
import numpy as np

from moshpp.marker_layout.edit_tools import marker_layout_load
from moshpp.mosh_head import MoSh, run_moshpp_once


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c3d", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subject-id", type=int, default=-1)
    parser.add_argument("--unit", default="m")
    parser.add_argument("--source-up", choices=("y", "z"), default="z")
    parser.add_argument("--start-frame", type=int, default=0, help="zero-based source row")
    parser.add_argument("--end-frame", type=int, default=-1, help="exclusive source row; -1 uses the end")
    parser.add_argument("--sample-step", type=int, default=1)
    parser.add_argument("--least-avail-markers", type=float, default=0.95)
    parser.add_argument("--optimize-fingers", action="store_true")
    parser.add_argument("--fit-shape", action="store_true", help="optimize 16 SMPL-X betas")
    parser.add_argument("--stagei-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    c3d_path = args.c3d.resolve()
    layout_path = args.layout.resolve()
    output_root = args.output.resolve()
    model_path = ROOT / "assets/avatar/smplx/SMPLX_NEUTRAL_moshpp.pkl"
    support_path = ROOT / "assets/avatar/smplx/moshpp_support"
    body_prior_path = support_path / "pose_body_prior.pkl"
    hand_prior_path = support_path / "pose_hand_prior.npz"

    required = (c3d_path, layout_path, model_path, body_prior_path, hand_prior_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required files: {}".format(", ".join(missing)))
    if args.sample_step < 1:
        raise ValueError("--sample-step must be at least 1")
    if args.start_frame < 0:
        raise ValueError("--start-frame cannot be negative")
    if not 0.0 < args.least_avail_markers <= 1.0:
        raise ValueError("--least-avail-markers must be in (0, 1]")

    marker_meta = marker_layout_load(str(layout_path))
    markers = list(marker_meta["marker_vids"])
    if not markers:
        raise ValueError("Marker layout has no assigned markers: {}".format(layout_path))

    capture = ezc3d.c3d(str(c3d_path))
    point_header = capture["header"]["points"]
    first_source_frame = int(point_header["first_frame"])
    source_frame_count = int(point_header["last_frame"]) - first_source_frame + 1
    source_frame_rate = float(point_header["frame_rate"])
    stop_row = source_frame_count if args.end_frame == -1 else min(args.end_frame, source_frame_count)
    if args.start_frame >= stop_row:
        raise ValueError("Selected source-frame interval is empty")
    selected_rows = np.arange(args.start_frame, stop_row, args.sample_step, dtype=np.int64)

    overrides = {
        "mocap.fname": str(c3d_path),
        "mocap.unit": args.unit,
        "mocap.rotate": [-90, 0, 0] if args.source_up == "z" else [0, 0, 0],
        "mocap.subject_id": args.subject_id,
        "mocap.only_markers": markers,
        "mocap.start_fidx": args.start_frame,
        "mocap.end_fidx": args.end_frame,
        "mocap.ds_rate": args.sample_step,
        "surface_model.type": "smplx",
        "surface_model.gender": "neutral",
        "surface_model.fname": str(model_path),
        "surface_model.dmpl_fname": None,
        "surface_model.num_betas": 16,
        "surface_model.dof_per_hand": 24,
        "surface_model.use_hands_mean": True,
        "moshpp.pose_body_prior_fname": str(body_prior_path),
        "moshpp.pose_hand_prior_fname": str(hand_prior_path),
        "moshpp.head_marker_corr_fname": None,
        "moshpp.perseq_mosh_stagei": True,
        "moshpp.optimize_fingers": args.optimize_fingers,
        "moshpp.optimize_face": False,
        "moshpp.optimize_toes": False,
        "moshpp.optimize_betas": args.fit_shape,
        "moshpp.optimize_dynamics": False,
        "moshpp.verbosity": 1,
        "moshpp.stagei_frame_picker.least_avail_markers": args.least_avail_markers,
        "dirs.support_base_dir": str(ROOT / "src/moshpp/support_data"),
        "dirs.work_base_dir": str(output_root),
        "dirs.marker_layout.fname": str(layout_path),
        "runtime.stagei_only": args.stagei_only,
    }
    cfg = MoSh.prepare_cfg(**overrides)
    stagei_path = Path(str(cfg.dirs.stagei_fname))
    stageii_path = Path(str(cfg.dirs.stageii_fname))
    npz_path = stageii_path.with_suffix(".npz")

    print("C3D:", c3d_path)
    print("Marker layout: {} ({} markers)".format(layout_path, len(markers)))
    print("Source frames: {}..{} at {} Hz".format(
        first_source_frame + int(selected_rows[0]),
        first_source_frame + int(selected_rows[-1]),
        source_frame_rate,
    ))
    print("Optimize fingers:", args.optimize_fingers)
    print("Fit shape:", args.fit_shape)
    print("Stage I:", stagei_path)
    print("Stage II:", stageii_path)

    if args.check_only:
        print("Configuration check OK; optimization was not started.")
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    # run_moshpp_once expects the original dot-key overrides. Passing the
    # already resolved DictConfig would make MoSh prepare it a second time and
    # stringify null values such as moshpp.betas_fname into "None".
    run_moshpp_once(overrides)

    if not stagei_path.is_file():
        raise RuntimeError("Stage I output was not created: {}".format(stagei_path))
    if args.stagei_only:
        print("Stage I completed:", stagei_path)
        return 0
    if not stageii_path.is_file():
        raise RuntimeError("Stage II output was not created: {}".format(stageii_path))

    result = MoSh.load_as_amass_npz(
        stageii_path,
        include_markers=True,
        include_extra_details=True,
    )
    fitted_count = int(np.asarray(result["trans"]).shape[0])
    if fitted_count != len(selected_rows):
        raise RuntimeError(
            "Expected {} fitted frames, got {}".format(len(selected_rows), fitted_count)
        )
    result["source_frame_numbers"] = first_source_frame + selected_rows
    result["source_relative_time_s"] = selected_rows.astype(np.float64) / source_frame_rate
    result["source_frame_rate"] = source_frame_rate
    result["source_c3d"] = str(c3d_path)
    result["source_marker_layout"] = str(layout_path)
    np.savez_compressed(str(npz_path), **result)

    report = {
        "method": "legacy MoSh++ SMPL-X Stage I and Stage II",
        "source_c3d": str(c3d_path),
        "source_sha256": sha256(c3d_path),
        "source_frame_rate": source_frame_rate,
        "source_frame_count": source_frame_count,
        "source_first_frame": first_source_frame,
        "source_up_axis": args.source_up,
        "source_units": args.unit,
        "subject_id": args.subject_id,
        "marker_layout": str(layout_path),
        "marker_layout_sha256": sha256(layout_path),
        "layout_marker_count": len(markers),
        "surface_model": str(model_path),
        "surface_model_sha256": sha256(model_path),
        "body_prior_sha256": sha256(body_prior_path),
        "hand_prior_sha256": sha256(hand_prior_path),
        "optimize_fingers": args.optimize_fingers,
        "optimize_betas": args.fit_shape,
        "sample_step": args.sample_step,
        "fitted_frame_count": fitted_count,
        "stagei": str(stagei_path),
        "stageii": str(stageii_path),
        "stageii_npz": str(npz_path),
    }
    report_path = output_root / "fitting_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print("MoSh++ completed successfully.")
    print("Saved:", npz_path)
    print("Report:", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
