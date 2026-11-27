"""Chest X-ray preprocessing shared by the notebook and training code.

Keeps inference-time preprocessing identical to training to avoid train/serve skew.
"""
from __future__ import annotations

import numpy as np
import skimage.io
import torchxrayvision as xrv
from torchvision import transforms as T


def load_cxr(path: str, size: int = 224) -> np.ndarray:
    """Load an X-ray (.png/.jpg) as a [1, size, size] float array in xrv's scale.

    Steps: grayscale -> normalize to [-1024, 1024] -> center crop -> resize.
    For DICOM inputs, read with pydicom and pass the pixel array through
    ``xrv.datasets.normalize(arr, arr.max())`` instead of the skimage read below.
    """
    img = skimage.io.imread(path)
    if img.ndim == 3:                         # RGB/RGBA -> grayscale
        img = img[..., :3].mean(axis=2)
    img = xrv.datasets.normalize(img, 255)    # 8-bit -> [-1024, 1024]
    img = img[None, ...]                       # add channel dim -> [1, H, W]
    tfm = T.Compose([xrv.datasets.XRayCenterCrop(),
                     xrv.datasets.XRayResizer(size)])
    return tfm(img)


def train_augmentations():
    """Light augmentations appropriate for chest X-rays.

    Avoid horizontal flips by default: cardiac silhouette / situs matters, and
    flipping can invert laterality-dependent findings. Prefer small rotations,
    translations, and mild intensity jitter.
    """
    try:
        import torchvision.transforms.v2 as T2
    except Exception:  # pragma: no cover
        return None
    return T2.Compose([
        T2.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        T2.RandomResizedCrop(224, scale=(0.9, 1.0), antialias=True),
    ])
