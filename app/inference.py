"""Inference wrapper: load the model, preprocess, score, and Grad-CAM.

Mirrors the notebooks exactly (preprocessing, logits->sigmoid, Grad-CAM) so the
served results match what you validated. Loads the fine-tuned checkpoint when a
path is given (and reads its stored img_size), else falls back to the generic
torchxrayvision model.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from skimage.transform import resize as sk_resize


def dicom_to_gray(path: str) -> np.ndarray:
    """Read a DICOM (.dcm) chest X-ray into an 8-bit grayscale array.

    Applies rescale slope/intercept, inverts MONOCHROME1 (so bone is bright), and
    min-max normalizes to 0-255 so it feeds the same preprocessing as a PNG/JPG.
    """
    import pydicom
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype("float32")
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + intercept
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr                     # invert so dense tissue is bright
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr - lo) / (hi - lo + 1e-8) * 255.0
    return arr.astype("uint8")


class XrayAnalyzer:
    def __init__(self, ckpt_path: str | None = None,
                 weights: str = "densenet121-res224-all",
                 device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = xrv.models.DenseNet(weights=weights).to(self.device).eval()
        self.img_size = 224
        self.fine_tuned = False
        if ckpt_path and os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=self.device)
            self.labels = list(ck["labels"])
            self.img_size = int(ck.get("img_size", 224))
            self.model.classifier = torch.nn.Linear(
                self.model.classifier.in_features, len(self.labels)).to(self.device)
            self.model.load_state_dict(ck["state_dict"])
            self.model.eval()
            self.fine_tuned = True
        else:
            self.labels = [p for p in self.model.pathologies if p]

    def to(self, device) -> "XrayAnalyzer":
        """Move the model to a device (used to grab the GPU inside a ZeroGPU call)."""
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        """uint8 image (HxW or HxWxC) -> [1, size, size] in xrv scale."""
        img = np.asarray(img)
        if img.ndim == 3:
            img = img[..., :3].mean(axis=2)
        img = xrv.datasets.normalize(img, 255)
        img = img[None, ...]
        img = xrv.datasets.XRayCenterCrop()(img)
        img = xrv.datasets.XRayResizer(self.img_size)(img)
        return img

    def to_tensor(self, img: np.ndarray) -> torch.Tensor:
        gray = self.preprocess(img)                     # [1, size, size]
        return torch.from_numpy(gray[None]).float().to(self.device)  # [1,1,size,size]

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        f = self.model.features(x)
        p = F.adaptive_avg_pool2d(F.relu(f), (1, 1)).flatten(1)
        return self.model.classifier(p)

    def scores(self, x: torch.Tensor) -> dict[str, float]:
        with torch.no_grad():
            if self.fine_tuned:
                probs = torch.sigmoid(self._logits(x))[0].cpu().numpy()
                return {n: float(p) for n, p in zip(self.labels, probs)}
            out = self.model(x)[0].cpu().numpy()        # generic: calibrated op_norm output
            return {p: float(s) for p, s in zip(self.model.pathologies, out) if p}

    def grad_cam(self, x: torch.Tensor, class_idx: int,
                 out_size: int | None = None) -> np.ndarray:
        out_size = out_size or self.img_size
        feats = self.model.features(x)
        feats.retain_grad()
        pooled = F.adaptive_avg_pool2d(F.relu(feats), (1, 1)).flatten(1)
        logits = self.model.classifier(pooled)
        self.model.zero_grad()
        logits[0, class_idx].backward()
        w = feats.grad[0].mean(dim=(1, 2))
        cam = F.relu((w[:, None, None] * feats.detach()[0]).sum(0))
        cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
        return sk_resize(cam, (out_size, out_size), order=1,
                         mode="constant", anti_aliasing=True)
