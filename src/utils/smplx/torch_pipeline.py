"""Preflight and saved-result workflow for the experimental PyTorch fitter."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from utils.markers.layout_io import atomic_json_write, sha256_file
from utils.smplx.torch_data import prepare_observations


def preflight(c3d, layout, *, model_path, vposer_dir, device="auto", optimize_fingers=False, imu_session=None, **selection):
    observations = prepare_observations(c3d, layout, **selection)
    report = observations.report.copy()
    blockers = []
    if imu_session is not None:
        from utils.smplx.imu_fitting import prepare_head_imu
        try:
            constraint = prepare_head_imu(observations, imu_session)
            observations = replace(observations, head_imu=constraint)
            report["head_imu"] = constraint.report
        except (ValueError, FileNotFoundError, KeyError) as exc:
            blockers.append(f"Head IMU baseline unavailable: {exc}")
    report["optimize_fingers"] = optimize_fingers
    if optimize_fingers and not any(kind in observations.marker_types for kind in ("finger_left", "finger_right")):
        blockers.append("Finger fitting requires explicit finger_left/finger_right marker mappings; the selected layout has none")
    modules = {name: importlib.util.find_spec(name) is not None
               for name in ("torch", "smplx", "human_body_prior", "omegaconf")}
    for name, present in modules.items():
        if not present:
            blockers.append(f"Missing {name}; activate the mocap_torch environment")
    model_path, vposer_dir = Path(model_path), Path(vposer_dir)
    report.update({"model_path": str(model_path.resolve()), "vposer_directory": str(vposer_dir.resolve()),
                   "runtime_modules": modules, "python": sys.version.split()[0], "requested_device": device})
    if not model_path.is_file():
        blockers.append(f"Missing SMPL-X NPZ model: {model_path}")
    else:
        with model_path.open("rb") as stream:
            if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/"):
                blockers.append(f"SMPL-X model is an LFS pointer: {model_path}")
        report["model_sha256"] = sha256_file(model_path)
    if modules["torch"]:
        import torch
        from utils.smplx.vposer import find_vposer_files
        from utils.smplx.torch_fitting import select_device

        report.update({"torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                       "cuda_available": torch.cuda.is_available()})
        try:
            chosen = select_device(device)
            report["device"] = str(chosen)
            report["gpu"] = torch.cuda.get_device_name(chosen) if chosen.type == "cuda" else None
        except (ValueError, RuntimeError) as exc:
            blockers.append(str(exc))
        try:
            config, checkpoint = find_vposer_files(vposer_dir)
            report["vposer_checkpoint_sha256"] = sha256_file(checkpoint)
            report["vposer_config_sha256"] = sha256_file(config)
        except (FileNotFoundError, ValueError) as exc:
            blockers.append(str(exc))
    report.update({"blockers": blockers, "ready": not blockers})
    return observations, report


def run_torch_fit(c3d, layout, output, *, model_path, vposer_dir, settings, device="auto", imu_session=None, **selection):
    from utils.smplx.torch_fitting import SurfaceMarkerModel, fit_marker_sequence, select_device
    from utils.smplx.vposer import VPoserPrior

    settings.validate()
    observations, report = preflight(c3d, layout, model_path=model_path, vposer_dir=vposer_dir,
                                     device=device, optimize_fingers=settings.optimize_fingers, imu_session=imu_session, **selection)
    output = Path(output)
    report_path, result_path = output / "fitting_report.json", output / "smplx_fit.npz"
    # Refuse before writing even preflight provenance into an earlier run.
    if result_path.exists() or report_path.exists():
        raise FileExistsError("Output already contains a fitting run; choose a fresh --output directory")
    output.mkdir(parents=True, exist_ok=True)
    atomic_json_write(output / "preflight_report.json", report)
    if not report["ready"]:
        raise RuntimeError("PyTorch fitting preflight failed: " + "; ".join(report["blockers"]))
    chosen = select_device(device)
    prior = VPoserPrior(vposer_dir, chosen)
    model = SurfaceMarkerModel(model_path, prior, observations, settings, chosen)
    report.update(prior.provenance)
    report.update({"settings": asdict(settings), "fit_started": True,
                   "hand_marker_counts": {kind: observations.marker_types.count(kind)
                                          for kind in ("finger_left", "finger_right")}})
    atomic_json_write(report_path, report)
    try:
        result, diagnostics = fit_marker_sequence(model, observations, settings)
        result.update({
            "source_c3d_sha256": report["source_sha256"], "model_sha256": report["model_sha256"],
            "vposer_checkpoint_sha256": prior.provenance["vposer_checkpoint_sha256"],
            "marker_layout_sha256": report["marker_layout_sha256"],
            "coordinate_system": "SMPL-X Y-up, meters",
            "fitting_settings_json": json.dumps(asdict(settings), sort_keys=True),
        })
        temporary = result_path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **result)
        os.replace(temporary, result_path)
        report.update(diagnostics)
        report.update({"fit_completed": True, "smplx_parameters": str(result_path.resolve())})
        atomic_json_write(report_path, report)
    except Exception as exc:
        report.update({"fit_failed": True, "fit_completed": False, "error": f"{type(exc).__name__}: {exc}"})
        atomic_json_write(report_path, report)
        raise
    return report
