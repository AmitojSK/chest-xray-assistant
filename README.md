---
title: Chest X-ray Assistant
sdk: gradio
sdk_version: 6.32.0
app_file: main.py
---

# Chest X-ray Assistant

**An end-to-end chest X-ray analysis demo: a fine-tuned multi-finding classifier, Grad-CAM
localization, a grounded LLM-drafted radiology report, and an educational chat assistant —
served as a Gradio + FastAPI app.**

> ⚠️ **Educational / portfolio project only. Not a medical device, not for diagnosis or clinical
> use.** Every output is an AI-generated draft that would require review by a qualified radiologist.

Inspired by the *concept* of [Lunit INSIGHT CXR](https://www.lunit.io/en/ai-radiology-software/insight-cxr)
(per-finding scores + localization), and extended with a grounded report + chat layer.

**▶ Live demo:** https://huggingface.co/spaces/AmitojSK/chest-xray-assistant — hosted on
Hugging Face Spaces (free ZeroGPU).

**🎬 Video walkthrough** — a short tour (upload → analysis + Grad-CAM → drafted report → chat → PDF export):

<a href="https://youtu.be/vgQw80wKdtY"><img src="docs/demo-thumbnail.png" alt="Watch the demo on YouTube" width="640"></a>

---

## What it does

Upload a frontal chest X-ray (**PNG/JPG or DICOM `.dcm`**) and get:

1. **Per-finding probabilities** for 7 findings from a fine-tuned DenseNet-121.
2. **Grad-CAM heatmap** localizing the model's attention (weakly-supervised, no box labels).
3. **A drafted radiology report** (TECHNIQUE / FINDINGS / IMPRESSION) with calibrated,
   confidence-tiered language and pertinent negatives.
4. **An educational tool-using agent** that answers questions about the result and chest
   conditions — it calls a **medical-knowledge tool** and the **X-ray analysis** as tools (Claude
   tool-calling), grounded and restricted to general education.
5. **A downloadable detailed report** (probabilities, tiers, locations, drafted text).

**Findings:** Cardiomegaly · Pleural Effusion · Atelectasis · Consolidation · Pneumothorax · Edema · Lung Lesion

---

## Results

Fine-tuned on **CheXpert** with patient-level splits, per-finding uncertainty handling,
`pos_weight` class balancing, cosine LR, and 320px progressive resizing (warm-started from a
224px run). Evaluated by **per-finding AUROC** on a held-out validation split.

| Finding | Val AUROC |
|---|---|
| Pleural Effusion | 0.874 |
| Cardiomegaly | 0.873 |
| Edema | 0.835 |
| Pneumothorax | 0.834 |
| Lung Lesion | 0.790 |
| Consolidation | 0.731 |
| Atelectasis | 0.698 |
| **Mean** | **0.805** |

Strong, well-represented findings (effusion, cardiomegaly, edema) score highest; subtle or
label-noisy findings (atelectasis, consolidation) lag — consistent with the chest X-ray
literature, where those findings are hard even for expert agreement.

> Metric note: AUROC (not "accuracy") is used throughout — chest X-ray labels are highly
> imbalanced, which makes raw accuracy misleading.

---

## Architecture

```
          ┌───────────────────────────┐
X-ray ───▶│ DenseNet-121 (fine-tuned)  │──▶ per-finding probabilities
          │   + Grad-CAM               │──▶ heatmap + anatomical location
          └───────────────────────────┘
                        │
                        ▼
           structured findings  (tiered: present / probable / possible)
                        │
                        ▼
          ┌───────────────────────────┐
          │  Report generator          │──▶ TECHNIQUE / FINDINGS / IMPRESSION
          │  (deterministic template)   │
          └───────────────────────────┘
                        │
                        ▼
          ┌───────────────────────────┐
          │  Tool-using chat agent      │──▶ educational Q&A (knowledge + analysis tools)
          │  (Claude API  or  local LLM)│
          └───────────────────────────┘
```

**Perception and language are decoupled.** The image model supplies the *facts*; the report
and chat layers supply the *language*, constrained to only the detected findings. This
grounding — plus confidence tiers and a guardrail check — is what keeps the generated text from
hallucinating findings.

---

## Demo

**▶ Try it live:** https://huggingface.co/spaces/AmitojSK/chest-xray-assistant

> Add screenshots to `docs/` and reference them here, e.g. `![App](docs/app.png)`.

---

## Project structure

```
.
├── notebooks/
│   ├── 01_starter_inference_gradcam.ipynb   # pretrained inference + Grad-CAM (day-one smoke test)
│   ├── 02_llm_report.ipynb                  # findings → grounded LLM report (+ guardrails)
│   └── 03_finetune_chexpert.ipynb           # fine-tune on CheXpert (the training pipeline)
├── src/
│   ├── data.py       # CXR preprocessing (shared with training)
│   ├── model.py      # load / adapt the torchxrayvision model
│   ├── gradcam.py    # Grad-CAM implementation
│   └── report.py     # findings → report (LLM + deterministic template) with confidence tiers
├── app/
│   ├── inference.py  # model load, scoring, Grad-CAM, DICOM decode
│   ├── app.py        # Gradio UI (analysis + chat)
│   ├── chat.py       # tool-using educational agent (Claude API / local LLM)
│   ├── knowledge.py  # curated medical knowledge base (the agent's search tool)
│   ├── server.py     # FastAPI: mounts the UI + a JSON /predict endpoint
│   └── requirements.txt
├── configs/findings.yaml   # target findings, CheXpert label map, uncertainty policy
├── main.py                 # Hugging Face Spaces entry point (launches app/app.py)
├── requirements.txt        # app + Space (ZeroGPU) runtime deps
└── README.md
```

> `data/`, images, and model checkpoints are git-ignored — patient images and weights are never
> committed. Put your trained checkpoint at `checkpoints/chexpert_densenet121_7find.pt`.

---

## Getting started

### Option A — Run the app locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r app/requirements.txt
python -m app.app
```

Open http://127.0.0.1:7860. For the JSON API + UI together:

```powershell
uvicorn app.server:app --port 8000     # UI at /, POST /predict, GET /health
```

Place your trained checkpoint at `checkpoints/chexpert_densenet121_7find.pt` (download it from
the training notebook's output). Without it, the app runs on the generic pretrained model and
says so at startup.

### Option B — Reproduce the model (Kaggle, free GPU)

1. Import `notebooks/03_finetune_chexpert.ipynb` into a Kaggle notebook.
2. Attach the **CheXpert-v1.0-small** dataset; set Accelerator = **GPU T4**, Internet = **On**.
3. **Save Version → Save & Run All (Commit)** (multi-hour run). The output contains the `.pt`.
4. `notebooks/01` and `02` are self-contained demos you can run the same way.

### Option C — Deploy to Hugging Face Spaces (free ZeroGPU)

The repo is Space-ready: `main.py` entry point, `requirements.txt` with CUDA torch + `spaces`,
and an `@spaces.GPU`-decorated inference path.

1. Create a **Gradio** Space with **ZeroGPU** hardware (Blank template).
2. Push this repo to the Space's git remote (or upload the files via the Files tab).
3. Upload the checkpoint to `checkpoints/chexpert_densenet121_7find.pt` via the **Files** tab
   (stored with Git LFS automatically).
4. (Optional) Enable the live chat: add `ANTHROPIC_API_KEY` (secret) and `XRAY_CHAT=claude`
   (variable) in **Settings → Variables and secrets**.

Live example: https://huggingface.co/spaces/AmitojSK/chest-xray-assistant

---

## Configuration (environment variables)

The app reads a local `.env` file (via `python-dotenv`) or real env vars:

| Variable | Default | Purpose |
|---|---|---|
| `XRAY_CKPT` | `checkpoints/chexpert_densenet121_7find.pt` | Fine-tuned checkpoint path |
| `XRAY_CHAT` | `auto` | Chat backend: `claude` / `local` / `off` / `auto` |
| `ANTHROPIC_API_KEY` | — | Required for the Claude chat backend |
| `XRAY_CLAUDE_MODEL` | `claude-opus-5-5` | Claude model for chat |
| `XRAY_SHARE` | `0` | `1` = public Gradio share link (handy on Kaggle's GPU) |

**Report:** the report is a deterministic **template** — it renders only the detected findings, so
it cannot hallucinate, and it needs no GPU or API key. **Chat** works best with the Claude API (a
tool-using agent); the local LLM backend is available but slow on CPU.

---

## How it was built

| Phase | What |
|---|---|
| **Data** | CheXpert-v1.0-small, frontal images; patient-level train/val split (leakage-checked); CheXpert uncertainty-label policy applied per finding (ignore / U-Ones / U-Zeros) |
| **Model** | `torchxrayvision` DenseNet-121 backbone + a fresh 7-finding head; fine-tuned with BCE + `pos_weight`, mixed precision, cosine LR; warm-started 224px → 320px (progressive resizing) |
| **Localization** | Grad-CAM over the last conv features; centroid → patient-side anatomical zone (image-left = patient-right) |
| **Report** | Structured findings → confidence tiers → a deterministic **template** report (grounded by construction: it renders only detected findings, so it cannot hallucinate). An LLM-report variant + a hallucination guardrail check live in `notebooks/02_llm_report.ipynb` but are intentionally not wired into the app |
| **Chat** | Educational **tool-using agent** (Claude tool-calling): a `search_medical_knowledge` tool over a curated knowledge base + a `get_analysis_findings` tool, so the model *decides* when to look things up; grounded, strict system prompt (no diagnosis); Claude API or local LLM |
| **Input** | Single uploader accepts **PNG/JPG or DICOM `.dcm`**; `pydicom` decodes DICOM (rescale slope/intercept, MONOCHROME1 invert, 8-bit) into the *same* preprocessing chain as a web image |
| **Serving** | Gradio UI + FastAPI; live preview on upload; chat reveals only after an analysis; downloadable detailed report |

---

## Safety & limitations

- **Not a diagnostic tool.** Outputs are AI drafts for education and require expert review.
- **Label noise is the ceiling.** CheXpert labels are derived from reports and are noisy for
  subtle findings — no amount of extra training fixes that, which is why ~0.80 mean AUROC is a
  realistic result rather than the (unachievable) "99%".
- **Generalization.** Trained/validated on CheXpert; performance on other scanners/populations
  will differ. Cross-dataset evaluation (e.g. on NIH ChestX-ray14) is the honest next step.
- **Grounding ≠ correctness.** The report only discusses detected findings, but it is only as
  reliable as the classifier beneath it.

---

## Tech stack

PyTorch · torchxrayvision · scikit-image / scikit-learn · **pydicom** (DICOM) · Grad-CAM ·
Gradio · FastAPI · Anthropic Claude API (tool-using agent, optional) · Qwen2.5 (optional local
chat LLM) · Kaggle (training) · Hugging Face Spaces + ZeroGPU (hosting)

## Acknowledgements

- [torchxrayvision](https://github.com/mlmed/torchxrayvision) — pretrained CXR models & utilities
- [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) (Stanford ML Group) — training data
- [NIH ChestX-ray14](https://www.kaggle.com/datasets/nih-chest-xrays/data) — cross-dataset testing
- [Lunit INSIGHT CXR](https://www.lunit.io/en/ai-radiology-software/insight-cxr) — design inspiration

## License & disclaimer

Released for educational purposes. **This software is not a medical device and must not be used
for diagnosis, triage, or treatment decisions.** The author(s) accept no liability for any use.
Dataset and model licenses (CheXpert, torchxrayvision, etc.) apply to their respective assets.
