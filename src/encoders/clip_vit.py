"""CLIP ViT-B/32 image and text embeddings."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import open_clip
import torch
from PIL import Image

from .base import ImageEncoder


class CLIPVisionEncoder(ImageEncoder):
    """open_clip ViT-B/32. Image and text vectors share one space."""

    name = "clip_vit_b32"

    def __init__(
        self,
        device: str = "cpu",
        l2_normalize: bool = True,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
    ):
        super().__init__(device=device, l2_normalize=l2_normalize)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        self.model = model
        self.model.eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model_name = model_name
        self.pretrained = pretrained

    @torch.inference_mode()
    def encode_pil(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            # open_clip ViT-B/32 vision width is typically 512
            return np.zeros((0, 512), dtype=np.float32)
        tensors = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        feats = self.model.encode_image(tensors)
        feats = feats.cpu().numpy().astype(np.float32)
        if self.l2_normalize:
            feats = self._l2_normalize(feats)
        return feats

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        """Return one L2-normalized text vector in the same space as encode_pil."""
        tokens = self.tokenizer([text]).to(self.device)
        feats = self.model.encode_text(tokens).float().cpu().numpy().astype(np.float32)
        if self.l2_normalize:
            feats = self._l2_normalize(feats)
        return feats[0]
