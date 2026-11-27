"""Grad-CAM for weakly-supervised localization on chest X-rays.

Same implementation as the starter notebook, importable for batch heatmap export
and for validation against VinDr-CXR bounding boxes.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from skimage.transform import resize as sk_resize


def grad_cam(model, img_t: torch.Tensor, class_idx: int, out_size: int = 224) -> np.ndarray:
    """Return an [out_size, out_size] heatmap in [0, 1] for one finding.

    ``img_t`` is a [1, 1, H, W] tensor on the same device as ``model``.
    Backprops the chosen finding's logit into the last conv feature maps.
    """
    model.eval()
    features = model.features(img_t)
    features.retain_grad()
    pooled = F.adaptive_avg_pool2d(F.relu(features), (1, 1)).flatten(1)
    logits = model.classifier(pooled)
    model.zero_grad()
    logits[0, class_idx].backward()

    grads = features.grad[0]                       # [C, h, w]
    fmap = features.detach()[0]                    # [C, h, w]
    weights = grads.mean(dim=(1, 2))               # [C]
    cam = F.relu((weights[:, None, None] * fmap).sum(0))
    cam = cam / (cam.max() + 1e-8)
    cam = cam.cpu().numpy()
    return sk_resize(cam, (out_size, out_size), order=1,
                     mode="constant", anti_aliasing=True)
