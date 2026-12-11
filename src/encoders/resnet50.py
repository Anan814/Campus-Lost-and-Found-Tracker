"""ResNet-50 ImageNet embedding stub (baseline)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from .base import ImageEncoder


class ResNet50Encoder(ImageEncoder):
    """Penultimate-layer ResNet-50 embeddings + optional L2 normalize."""

    name = "resnet50"

    def __init__(self, device: str = "cpu", l2_normalize: bool = True, weights: str = "IMAGENET1K_V2"):
        super().__init__(device=device, l2_normalize=l2_normalize)
        weight_enum = getattr(models.ResNet50_Weights, weights, models.ResNet50_Weights.IMAGENET1K_V2)
        backbone = models.resnet50(weights=weight_enum)
        # Drop classification head → 2048-d pooled features
        self.model = nn.Sequential(*(list(backbone.children())[:-1])).to(self.device)
        self.model.eval()
        self.transform = weight_enum.transforms()

    @torch.inference_mode()
    def encode_pil(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, 2048), dtype=np.float32)
        tensors = torch.stack([self.transform(img) for img in images]).to(self.device)
        feats = self.model(tensors).flatten(1).cpu().numpy().astype(np.float32)
        if self.l2_normalize:
            feats = self._l2_normalize(feats)
        return feats
