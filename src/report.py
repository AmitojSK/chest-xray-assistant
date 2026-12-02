"""Findings -> grounded professional report (Option B), with confidence tiers.

Turns the classifier's per-finding probabilities (plus optional Grad-CAM
locations) into a structured findings object, assigns a CONFIDENCE TIER to each
detected finding, and renders a report either with an LLM (grounded prompt) or a
deterministic template.

Two safety mechanisms:
1. Grounding - the model is told ONLY the detected findings and the pertinent
   negatives, and cannot introduce anything else.
2. Calibrated language - each finding carries a tier (present / probable /
   possible); language never exceeds the tier.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

DISCLAIMER = ("AI-generated draft for educational purposes only; not a diagnosis. "
              "Requires review by a qualified radiologist.")

# Tier cutoffs. REPORT_FLOOR is the default detection threshold; TIER_* are the
# (global) language gradations applied to any detected finding.
REPORT_FLOOR = 0.50    # default floor: below this -> pertinent negative
TIER_PRESENT = 0.70    # >= -> 'present'
TIER_PROBABLE = 0.55   # >= -> 'probable'; between floor and this -> 'possible'

# Per-finding detection thresholds: the probability floor below which a finding is
# reported as a pertinent negative. These are HEURISTIC operating points, NOT tuned on
# a validation set (we don't persist val scores, and published thresholds are
# model-specific so they don't transfer). Two axes set them:
#   * clinical miss-cost          -> LOWER floor (more sensitive) for dangerous findings;
#   * label noise / low AUROC / non-urgency -> HIGHER floor (more specific) so a noisy
#     finding doesn't flood the report with low-value false positives.
# The principled replacement is per-finding tuning on validation (maximise Youden's J or
# F1, or fix a target sensitivity) once probabilities are calibrated -- see notes 05.
# Any finding not listed falls back to REPORT_FLOOR.
FINDING_FLOORS = {
    "Pneumothorax":     0.30,   # life-threatening (tension PTX) -> maximise sensitivity
    "Edema":            0.40,   # pulmonary edema / fluid overload -> actionable
    "Pleural Effusion": 0.45,   # actionable; model strong (AUROC ~0.87) -> control FPs
    "Consolidation":    0.45,   # ?pneumonia, actionable; labels noisy -> not too low
    "Lung Lesion":      0.45,   # ?malignancy, actionable; moderate reliability
    "Cardiomegaly":     0.50,   # chronic, not an emergency -> standard cut
    "Atelectasis":      0.55,   # common, often minor; noisiest label (AUROC ~0.70)
}


def confidence_tier(p: float, floor: float = REPORT_FLOOR,
                    probable: float = TIER_PROBABLE,
                    present: float = TIER_PRESENT) -> Optional[str]:
    """Map a probability to a reporting confidence tier (or None = negative).

    `floor` is the detection threshold and is checked FIRST, so a per-finding floor
    above `probable` is honoured (that finding simply has no 'possible' band).
    """
    if p < floor:
        return None
    if p >= present:
        return "present"
    if p >= probable:
        return "probable"
    return "possible"


def heatmap_location(cam: np.ndarray) -> str:
    """Approximate anatomical zone from a Grad-CAM heatmap.

    NOTE: on a frontal chest X-ray the image is viewed as if facing the patient,
    so the LEFT side of the image is the patient's RIGHT. We report patient side.
    """
    h, w = cam.shape
    ys, xs = np.where(cam >= 0.6 * cam.max())
    if len(xs) == 0:
        return "indeterminate location"
    cx, cy = xs.mean() / w, ys.mean() / h
    side = "right" if cx < 0.5 else "left"          # image-left == patient-right
    zone = "upper" if cy < 0.4 else ("mid" if cy < 0.66 else "lower")
    return f"{side} {zone} zone"


def structure_findings(scores: dict[str, float],
                       locations: Optional[dict[str, str]] = None,
                       floors=None,
                       probable: float = TIER_PROBABLE,
                       present: float = TIER_PRESENT) -> dict:
    """Split findings into tiered detections and pertinent negatives.

    `floors` is the detection threshold: None (default) uses the per-finding
    FINDING_FLOORS map; a {finding: floor} dict overrides it; a single float applies
    one global floor to every finding.
    """
    locations = locations or {}
    floors = FINDING_FLOORS if floors is None else floors
    detected, negatives = [], []
    for name, prob in scores.items():
        if not name:
            continue
        fl = floors.get(name, REPORT_FLOOR) if isinstance(floors, dict) else float(floors)
        tier = confidence_tier(float(prob), fl, probable, present)
        if tier is None:
            negatives.append(name)
            continue
        item = {"finding": name, "probability": round(float(prob), 3), "tier": tier}
        if name in locations:
            item["location"] = locations[name]
        detected.append(item)
    detected.sort(key=lambda d: d["probability"], reverse=True)
    return {"detected": detected, "pertinent_negatives": negatives}


SYSTEM_PROMPT = (
    "You are a radiology reporting assistant. You are given findings DETECTED by an "
    "image-analysis model (each with a probability, a CONFIDENCE tier, and an optional "
    "location) and a list of findings that were checked and NOT detected. Write a concise "
    "chest X-ray report with three sections: TECHNIQUE, FINDINGS, IMPRESSION.\n"
    "STRICT RULES:\n"
    "1. Discuss ONLY the findings provided. Never introduce any finding not in the lists.\n"
    "2. Match your language to each finding's CONFIDENCE tier, and never exceed it:\n"
    "   - 'present'  -> state directly (e.g., 'There is cardiomegaly.').\n"
    "   - 'probable' -> hedge (e.g., 'probable ...', 'likely ...').\n"
    "   - 'possible' -> hedge strongly and recommend correlation.\n"
    "3. Describe findings in standard radiological language; state the location if given.\n"
    "4. State the key pertinent negatives from the not-detected list.\n"
    "5. For TECHNIQUE, write exactly 'Frontal chest radiograph.' Do NOT specify a "
    "projection (PA/AP/lateral), positioning, or technical quality you were not given.\n"
    "6. Do NOT invent measurements, prior-study comparisons, or clinical history.\n"
    f"7. End the report with exactly this line: {DISCLAIMER}"
)


def build_user_prompt(structured: dict) -> str:
    """Render the structured findings into the user message for the LLM."""
    lines = ["DETECTED FINDINGS (finding | tier | probability | location):"]
    if structured["detected"]:
        for d in structured["detected"]:
            loc = d.get("location", "n/a")
            lines.append(f"- {d['finding']} | {d['tier']} | {d['probability']} | {loc}")
    else:
        lines.append("- None above reporting threshold.")
    lines.append("\nCHECKED BUT NOT DETECTED (pertinent negatives):")
    lines.append(", ".join(structured["pertinent_negatives"]) or "None")
    lines.append("\nWrite the report now.")
    return "\n".join(lines)


def generate_report(structured: dict, tokenizer, model, max_new_tokens: int = 400) -> str:
    """Generate the report with a HuggingFace causal LM (chat template)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(structured)},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True).strip()


def template_report(structured: dict) -> str:
    """Deterministic grounded report (no LLM) - the app's zero-dependency fallback.

    Can only state what the classifier detected, so it never hallucinates.
    """
    tierword = {"present": "", "probable": "probable ", "possible": "possible "}
    lines = ["TECHNIQUE:", "Frontal chest radiograph.", "", "FINDINGS:"]
    if structured["detected"]:
        for d in structured["detected"]:
            loc = ""
            if d.get("location") and d["location"] != "n/a":
                loc = f" in the {d['location']}"
            sent = f"{tierword[d['tier']]}{d['finding']}{loc}".strip()
            sent = sent[0].upper() + sent[1:]
            hedge = "; clinical correlation advised" if d["tier"] == "possible" else ""
            lines.append(f"- {sent}{hedge}.")
    else:
        lines.append("- No significant abnormality detected among the screened findings.")
    negs = ", ".join(structured["pertinent_negatives"]) or "None"
    lines += ["", f"No evidence of: {negs}.", "", "IMPRESSION:"]
    if structured["detected"]:
        names = ", ".join(d["finding"] for d in structured["detected"])
        lines.append(f"Findings as above ({names}). Clinical correlation recommended.")
    else:
        lines.append("No acute cardiopulmonary abnormality detected.")
    lines += ["", DISCLAIMER]
    return "\n".join(lines)
