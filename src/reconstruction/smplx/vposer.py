"""Strict loading of licensed VPoser v2 weights using the upstream architecture."""

from __future__ import annotations

from pathlib import Path
import re

import torch
from torch import nn

from preprocessing.markers.layout_io import sha256_file


def find_vposer_files(directory: Path) -> tuple[Path, Path]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Pretrained VPoser v2 directory not found: {directory}. "
            "Download VPoser v2 from https://smpl-x.is.tue.mpg.de/download.php "
            "and pass the extracted directory with --vposer-dir."
        )
    checkpoints = sorted((directory / "snapshots").glob("*.ckpt"))
    configs = sorted(directory.glob("*.yaml")) + sorted(directory.glob("*.yml"))
    if not checkpoints or len(configs) != 1:
        raise ValueError(
            "VPoser directory must contain one YAML configuration and "
            "snapshots/*.ckpt checkpoints; select a specific v2 experiment directory"
        )
    if len(checkpoints) > 1:
        # Official V02_05 ships epochs 08 and 13. Select the greatest epoch,
        # independently of extraction order or filesystem modification times.
        epochs = [re.search(r"epoch=(\d+)", p.name) for p in checkpoints]
        if not all(epochs) or len({int(m[1]) for m in epochs}) != len(epochs):
            raise ValueError("Ambiguous VPoser checkpoints; keep one selected checkpoint in the experiment directory")
        checkpoints = [max(zip(epochs, checkpoints), key=lambda pair: int(pair[0][1]))[1]]
    return configs[0], checkpoints[0]


class VPoserPrior(nn.Module):
    """Expose the upstream rotation-matrix decoder without legacy AA conversion.

    Frozen network weights still propagate gradients to the latent pose input.
    No random-weight fallback: all encoder/decoder tensors must match exactly.
    """

    def __init__(self, directory: Path, device: torch.device):
        super().__init__()
        from human_body_prior.models.vposer_model import VPoser
        from omegaconf import OmegaConf

        config, checkpoint = find_vposer_files(directory)
        self.network = VPoser(OmegaConf.load(config))
        # Official v2 checkpoints contain a plain tensor state_dict. Restrict
        # deserialization instead of executing a model definition from the archive.
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload)
        state = {k.removeprefix("vp_model."): v for k, v in state.items()}
        expected = self.network.state_dict()
        state = {k: v for k, v in state.items() if k in expected}
        self.network.load_state_dict(state, strict=True)
        self.network.requires_grad_(False)
        self.network.eval()
        self.to(device)
        self.latent_size = self.network.latentD
        self.provenance = {
            "vposer_directory": str(Path(directory).resolve()),
            "vposer_checkpoint": str(checkpoint.resolve()),
            "vposer_checkpoint_sha256": sha256_file(checkpoint),
            "vposer_config_sha256": sha256_file(config),
            "vposer_trained_weights_loaded": True,
        }

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.network.decoder_net(latent).reshape(-1, 21, 3, 3)

    def encode(self, body_axis_angles: torch.Tensor) -> torch.Tensor:
        return self.network.encode(body_axis_angles).mean
