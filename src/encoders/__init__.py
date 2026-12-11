from .base import ImageEncoder
from .resnet50 import ResNet50Encoder
from .clip_vit import CLIPVisionEncoder

__all__ = ["ImageEncoder", "ResNet50Encoder", "CLIPVisionEncoder"]


def build_encoder(name: str, device: str = "cpu", **kwargs) -> ImageEncoder:
    """Factory: name in {resnet50, clip, ViT-B-32, clip_vit_b32}."""
    key = name.lower().replace("/", "-").replace("_", "-")
    if key in {"resnet50", "resnet-50"}:
        return ResNet50Encoder(device=device, **kwargs)
    if key in {"clip", "vit-b-32", "clip-vit-b-32", "clip-vit-b/32"}:
        return CLIPVisionEncoder(device=device, **kwargs)
    raise ValueError(f"Unknown encoder: {name}")
