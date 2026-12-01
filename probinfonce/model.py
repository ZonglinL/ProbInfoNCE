from collections.abc import Mapping
from pathlib import Path

import numpy as np
import timm
import torch
from safetensors.torch import load_file
from torch import nn

from .config import OPTIMAL


def tensor_state(path):
    if Path(path).suffix == ".safetensors":
        return load_file(str(path))
    # The released CAV checkpoints also carry NumPy's random generator state.
    numpy_rng = (np.core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType)
    with torch.serialization.safe_globals(list(numpy_rng)):
        state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model", "model_state_dict", "state_dict"):
        if isinstance(state, Mapping) and isinstance(state.get(key), Mapping):
            state = state[key]
            break
    if not isinstance(state, Mapping) or not state or not all(
        isinstance(value, torch.Tensor) for value in state.values()
    ):
        raise ValueError(f"Expected a model state dict in {path}")
    return {key.removeprefix("module."): value for key, value in state.items()}


class GeoEncoder(nn.Module):
    def __init__(self, initialization=None, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(
            OPTIMAL.model_name, pretrained=pretrained, num_classes=0,
        )
        self.head_var = nn.Sequential(
            nn.Linear(self.backbone.num_features, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
            nn.Softplus(),
        )
        if initialization:
            state = tensor_state(initialization)
            classifier = self.backbone.pretrained_cfg["classifier"]
            state.pop(f"{classifier}.weight", None)
            state.pop(f"{classifier}.bias", None)
            self.backbone.load_state_dict(state, strict=True)

    def forward(self, images):
        pooled = self.backbone(images)
        scale = self.head_var(pooled.float())
        return pooled, scale

    def load_checkpoint(self, path):
        state = tensor_state(path)
        state.pop("logit_scale", None)
        state = {
            "backbone." + key.removeprefix("model.") if key.startswith("model.") else key: value
            for key, value in state.items()
        }
        self.load_state_dict(state, strict=True)
