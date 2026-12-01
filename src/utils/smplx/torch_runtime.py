"""Verify CUDA execution and licensed SMPL-X/VPoser runtime without fitting."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


def verify_torch_environment(model_path: Path, vposer_dir: Path | None = None, device="auto"):
    import numpy as np
    import smplx
    import torch
    from omegaconf import OmegaConf
    from human_body_prior.models.vposer_model import VPoser
    from utils.smplx.torch_fitting import select_device

    viewer_modules = ("cv2", "av", "mujoco", "glfw", "PIL", "tkinter", "pandas", "h5py",
                      "scipy", "pupil_labs.realtime_api", "OCP")
    for name in viewer_modules:
        importlib.import_module(name)
    chosen = select_device(device)
    body = smplx.SMPLXLayer(str(model_path), ext="npz", num_betas=16, use_pca=False).to(chosen)
    betas = torch.zeros(2, 16, device=chosen, requires_grad=True)
    output = body(betas=betas)
    output.vertices.square().mean().backward()
    if not torch.isfinite(betas.grad).all() or betas.grad.norm() == 0:
        raise RuntimeError("SMPL-X shape derivatives failed runtime verification")
    provenance = {"pretrained_vposer_weights_checked": False}
    if vposer_dir is None:
        # Explicit architecture-only check; this is never used for marker fitting.
        network = VPoser(OmegaConf.create({"model_params": {"num_neurons": 512, "latentD": 32}})).to(chosen).eval()
        decode, latent_size = network.decoder_net, network.latentD
    else:
        from utils.smplx.vposer import VPoserPrior
        prior = VPoserPrior(vposer_dir, chosen)
        decode, latent_size = prior, prior.latent_size
        provenance.update(prior.provenance)
        provenance["pretrained_vposer_weights_checked"] = True
    latent = torch.zeros(2, latent_size, device=chosen, requires_grad=True)
    decode(latent).sum().backward()
    if not torch.isfinite(latent.grad).all() or latent.grad.norm() == 0:
        raise RuntimeError("VPoser latent derivatives failed runtime verification")
    if chosen.type == "cuda":
        torch.cuda.synchronize()
    return {
        "python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
        "cuda": torch.version.cuda, "device": str(chosen),
        "gpu": torch.cuda.get_device_name(chosen) if chosen.type == "cuda" else None,
        "compute_capability": list(torch.cuda.get_device_capability(chosen)) if chosen.type == "cuda" else None,
        "smplx_vertices": list(output.vertices.shape), "smplx_beta_gradient_norm": float(betas.grad.norm()),
        "vposer_latent_gradient_norm": float(latent.grad.norm()),
        "viewer_imports_ok": True, **provenance,
    }
