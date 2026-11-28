"""Tiny medical knowledge base + retrieval for the chat (a lightweight RAG layer).

Curated, educational reference text for the 7 findings and a few general chest X-ray concepts.
`retrieve()` does keyword-overlap retrieval (boosted for the findings the model actually detected)
and returns the top passages, which the chat injects into its grounding context so answers are
grounded in curated material rather than the LLM's unverified memory.

Educational only — not clinical reference.
"""
from __future__ import annotations

import re

# title -> passage. Kept short and plain-language on purpose.
KNOWLEDGE: dict[str, str] = {
    "Cardiomegaly": (
        "Cardiomegaly means an enlarged heart. On a frontal chest X-ray it is suggested when the "
        "heart's width is more than about half the chest's width (cardiothoracic ratio > 0.5 on a "
        "PA film). Common associations include high blood pressure, heart-valve disease, and "
        "cardiomyopathy. It is a sign, not a diagnosis, and needs clinical correlation."
    ),
    "Pleural Effusion": (
        "A pleural effusion is fluid between the lung and the chest wall (in the pleural space). "
        "On an X-ray it shows as blunting of the sharp angle where the diaphragm meets the ribs "
        "(the costophrenic angle) and a hazy opacity at the lung base. Causes include heart "
        "failure, infection, and malignancy."
    ),
    "Atelectasis": (
        "Atelectasis is partial or complete collapse of lung tissue, so part of the lung is "
        "airless. X-ray signs include increased opacity and volume loss (shift of fissures or "
        "structures toward the collapsed area). It is often from a blocked airway, after surgery, "
        "or next to an effusion. It is one of the more subtle, label-noisy findings."
    ),
    "Consolidation": (
        "Consolidation is lung air spaces filled with fluid, pus, blood, or cells instead of air, "
        "producing a dense white area, sometimes with air bronchograms (dark airways within the "
        "white lung). Pneumonia is the classic cause. It overlaps radiographically with other "
        "opacities, which makes it hard to label reliably."
    ),
    "Pneumothorax": (
        "A pneumothorax is air in the pleural space that lets the lung collapse away from the "
        "chest wall. On an X-ray you look for a thin white line (the lung edge) with no lung "
        "markings beyond it. It can follow trauma, lung disease, or occur spontaneously; a large "
        "or tension pneumothorax is an emergency."
    ),
    "Edema": (
        "Pulmonary edema is fluid in the lung tissue and air spaces, usually from the heart "
        "failing to pump effectively (cardiogenic). X-ray signs include hazy opacities spreading "
        "from the center of the lungs, thickened interlobular lines (Kerley B lines), and often an "
        "enlarged heart and effusions."
    ),
    "Lung Lesion": (
        "A lung lesion here is a focal abnormality such as a nodule or mass — a rounded spot in "
        "the lung. Small ones (nodules) are often benign (old infection, granuloma); larger ones "
        "(masses) raise more concern and usually prompt a CT scan. In this app it is the proxy "
        "label for nodule/mass, and it is sparsely labeled, so scores are noisier."
    ),
    "General: what a chest X-ray shows": (
        "A chest X-ray is a 2D projection where dense tissue (bone, heart, fluid) looks white and "
        "air-filled lung looks dark. It is a fast, low-dose screening test; subtle or overlapping "
        "findings are often confirmed with CT."
    ),
    "General: PA vs AP and frontal view": (
        "A frontal chest X-ray is taken from front-to-back (AP) or back-to-front (PA). On a frontal "
        "film the image is mirrored relative to the patient, so the LEFT side of the image is the "
        "patient's RIGHT. This model is frontal-only."
    ),
    "General: AI estimates are not a diagnosis": (
        "The probabilities here are uncertain estimates from a machine-learning model trained on "
        "public data, not a diagnosis. They can be wrong in either direction and must be reviewed "
        "by a qualified radiologist."
    ),
}

_STOP = {"the", "a", "an", "is", "are", "of", "and", "or", "to", "in", "on", "it", "for",
         "with", "what", "does", "this", "that", "mean", "means", "my", "me", "can", "could"}


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 2}


def retrieve(query: str, findings: list[str] | None = None, k: int = 3) -> str:
    """Return the top-k knowledge passages for a query, boosting detected findings."""
    q = _tokens(query)
    boost = {f.lower() for f in (findings or [])}
    scored = []
    for title, text in KNOWLEDGE.items():
        score = len(q & _tokens(title + " " + text))
        if any(b in title.lower() for b in boost):   # boost findings in the current analysis
            score += 3
        if score > 0:
            scored.append((score, title, text))
    scored.sort(key=lambda s: s[0], reverse=True)
    return "\n\n".join(f"[{t}] {txt}" for _, t, txt in scored[:k])
