"""Load and adapt the torchxrayvision DenseNet-121 for fine-tuning (Phase 2)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchxrayvision as xrv

DEFAULT_WEIGHTS = "densenet121-res224-all"


def load_pretrained(weights: str = DEFAULT_WEIGHTS) -> xrv.models.DenseNet:
    """Return the pretrained multi-finding DenseNet-121 (eval mode)."""
    return xrv.models.DenseNet(weights=weights).eval()


def adapt_head(model: xrv.models.DenseNet, num_findings: int) -> xrv.models.DenseNet:
    """Replace the classifier with a fresh head for your target findings.

    The DenseNet-121 feature extractor outputs 1024 channels. We swap in a new
    linear layer sized to ``num_findings`` and leave the backbone to be fine-tuned.
    Use ``BCEWithLogitsLoss`` (multi-label) on the raw logits this head returns.
    """
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_findings)
    # Predict raw logits so training can use BCEWithLogitsLoss directly.
    model.apply_sigmoid = False
    model.op_threshs = None
    return model


def forward_logits(model: xrv.models.DenseNet, x: torch.Tensor) -> torch.Tensor:
    """Forward pass returning pre-sigmoid logits [B, num_findings]."""
    import torch.nn.functional as F
    feats = model.features(x)
    pooled = F.adaptive_avg_pool2d(F.relu(feats), (1, 1)).flatten(1)
    return model.classifier(pooled)
