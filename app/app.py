"""Gradio app: upload a chest X-ray -> scores + Grad-CAM + grounded report.

Run locally:        python -m app.app
Run on Kaggle:      set XRAY_SHARE=1 for a public link; set XRAY_CKPT to the .pt path.

The report is a deterministic, grounded TEMPLATE: it can only state findings the classifier
detected, so it cannot hallucinate. Any LLM-generated discussion happens in the chat assistant
on top of that report (see app/chat.py).

Env vars:
  XRAY_CKPT   path to the fine-tuned checkpoint (default checkpoints/..._7find.pt)
  XRAY_SHARE  '1' to create a public Gradio share link (for Kaggle)
"""
from __future__ import annotations

import datetime
import inspect
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load a local .env file if present (ANTHROPIC_API_KEY, XRAY_*). Must run before config reads.
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ZeroGPU (Hugging Face Spaces): import `spaces` BEFORE torch so GPU work can be deferred to
# @GPU-decorated functions. Falls back to a no-op decorator off Spaces (e.g. locally).
try:
    import spaces
    GPU = spaces.GPU
except Exception:
    def GPU(fn=None, **kwargs):
        return fn if callable(fn) else (lambda f: f)

import numpy as np
import torch
import gradio as gr
import matplotlib.cm as cm

from app.inference import XrayAnalyzer, dicom_to_gray
from app import chat
from src.report import structure_findings, heatmap_location, template_report

CKPT = os.environ.get("XRAY_CKPT", "checkpoints/chexpert_densenet121_7find.pt")

analyzer = XrayAnalyzer(ckpt_path=CKPT if os.path.exists(CKPT) else None)
print(f"[app] model: {'fine-tuned ' + CKPT if analyzer.fine_tuned else 'generic pretrained'}"
      f" | img_size {analyzer.img_size} | report: template (deterministic)")


def _overlay(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    g = (gray - gray.min()) / (np.ptp(gray) + 1e-8)
    rgb = np.stack([g, g, g], axis=-1)
    heat = cm.jet(cam)[..., :3]
    mask = (cam[..., None] > 0.25)
    return ((1 - alpha) * rgb + alpha * heat * mask).clip(0, 1)


def _load_any(path):
    """Load a PNG/JPG/DICOM upload into an 8-bit grayscale array (or None)."""
    if not path:
        return None
    if str(path).lower().endswith((".dcm", ".dicom")):
        return dicom_to_gray(path)
    import skimage.io
    img = skimage.io.imread(path)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    if img.dtype != np.uint8:
        lo, hi = float(img.min()), float(img.max())
        img = ((img - lo) / (hi - lo + 1e-8) * 255.0).astype(np.uint8)
    return img


@GPU
def run_analysis(image, floors=None):
    """Core analysis (used by both the UI and the /predict API).

    `floors` sets the detection threshold: None uses the per-finding FINDING_FLOORS
    map (the default); pass a float for a single global override (the API exposes this).
    """
    analyzer.to("cuda" if torch.cuda.is_available() else "cpu")   # ZeroGPU: GPU is live here
    gray = analyzer.preprocess(image)[0]                      # [size, size]
    x = torch.from_numpy(gray[None, None]).float().to(analyzer.device)
    scores = analyzer.scores(x)

    base = structure_findings(scores, floors=floors)
    locations = {d["finding"]: heatmap_location(
        analyzer.grad_cam(x, analyzer.labels.index(d["finding"])))
        for d in base["detected"]}
    structured = structure_findings(scores, locations=locations, floors=floors)

    top = max(scores, key=scores.get)                         # always show one heatmap
    overlay = _overlay(gray, analyzer.grad_cam(x, analyzer.labels.index(top)))

    report = template_report(structured)   # deterministic + grounded: cannot assert undetected findings

    context = chat.build_context(scores, structured, report)
    return {"overlay": overlay, "scores": scores, "structured": structured,
            "report": report, "context": context}


def write_detailed_report(r: dict) -> str:
    """Write a full report (probabilities, tiers, locations, drafted text) and return its path."""
    scores, structured = r["scores"], r["structured"]
    tiers = {d["finding"]: d["tier"] for d in structured["detected"]}
    lines = [
        "# Chest X-ray Analysis — Detailed Report", "",
        f"_Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}_  ",
        f"_Model: {'fine-tuned' if analyzer.fine_tuned else 'generic'} DenseNet-121, "
        f"{analyzer.img_size}px · per-finding detection thresholds_", "",
        "## Per-finding probabilities", "", "| Finding | Probability | Tier |", "|---|---|---|",
    ]
    for k, v in sorted(scores.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v:.0%} | {tiers.get(k, '—')} |")
    lines += ["", "## Detected findings (above threshold)", ""]
    if structured["detected"]:
        for d in structured["detected"]:
            lines.append(f"- **{d['finding']}** — {d['tier']}, {d['probability']:.0%}, "
                         f"{d.get('location', 'n/a')}")
    else:
        lines.append("- None above threshold.")
    lines += ["", "## Drafted report", "", r["report"], "", "---",
              "_Educational use only; not a diagnosis. Requires review by a qualified radiologist._"]
    path = os.path.join(tempfile.gettempdir(), "chest_xray_detailed_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def build_demo():
    css = (".ask-box button {background: var(--button-primary-background-fill) !important; "
           "color: var(--button-primary-text-color) !important; "
           "border-color: var(--button-primary-border-color) !important;}")
    with gr.Blocks(title="Chest X-ray Analyzer", css=css) as demo:
        gr.Markdown(
            "# Chest X-ray Analyzer\n"
            "Upload a frontal chest X-ray for per-finding probabilities, a Grad-CAM "
            "localization heatmap, and an AI-drafted report.\n\n"
            "**Educational use only - not a medical device, not a diagnosis.**")
        with gr.Row():
            with gr.Column():
                upload = gr.File(label="Upload chest X-ray (PNG, JPG, or DICOM .dcm)",
                                 file_types=["image", ".dcm", ".dicom"], type="filepath")
                preview = gr.Image(label="Uploaded X-ray", interactive=False, height=460,
                                   visible=False)
                change_btn = gr.Button("Change image", variant="secondary", visible=False)
                btn = gr.Button("Analyze", variant="primary", interactive=False)
            with gr.Column():
                out_img = gr.Image(label="Grad-CAM (top finding)")
                out_scores = gr.Label(label="Findings - probability", num_top_classes=7)
        ctx = gr.State("")

        # Chat-only panel: Analyze posts the drafted report as the assistant's first message,
        # then enables the question box + Ask button. No separate report textbox.
        with gr.Group():
            gr.Markdown("## Chest X-ray Assistant\n"
                        "Upload an image and click **Analyze** — the drafted report appears "
                        "below, then ask follow-up questions. Educational only, not medical advice.")
            # Gradio Chatbot API varies by version: v4/v5 take type="messages"; v6 dropped the
            # kwarg (messages is the default); very old versions only support tuple format.
            try:
                _gr_major = int(gr.__version__.split(".")[0])
            except Exception:
                _gr_major = 6
            _has_type = "type" in inspect.signature(gr.Chatbot.__init__).parameters
            if _has_type:
                chatbot = gr.Chatbot(type="messages", height=420, label="Assistant")
                msg_format = True
            else:
                chatbot = gr.Chatbot(height=420, label="Assistant")
                msg_format = _gr_major >= 5       # v6 defaults to messages; <4 uses tuples
            question = gr.Textbox(
                show_label=False, interactive=False, visible=False, lines=1, max_lines=4,
                submit_btn="Ask", stop_btn=False, elem_classes=["ask-box"],
                placeholder="Ask about the findings, e.g. 'What is pneumothorax?'")
            download = gr.DownloadButton("Download detailed report",
                                         interactive=False, visible=False)

        def ui_analyze(upload_path):
            arr = _load_any(upload_path)
            if arr is None:
                return None, {}, [], "", None
            r = run_analysis(arr)
            label_scores = {k: round(v, 3)
                            for k, v in sorted(r["scores"].items(), key=lambda kv: -kv[1])}
            seed = ([{"role": "assistant", "content": r["report"]}] if msg_format
                    else [[None, r["report"]]])
            return r["overlay"], label_scores, seed, r["context"], write_detailed_report(r)

        def add_user(message, history):
            # Step 1: immediately show the user's message and clear the input.
            if not message or not message.strip():
                return message, history
            history = history or []
            if msg_format:
                return "", history + [{"role": "user", "content": message}]
            return "", history + [[message, None]]

        def bot_reply(history, context):
            # Step 2: generate the answer (the chat shows a thinking indicator meanwhile).
            history = history or []
            if not history:
                return history
            context = context or "No analysis has been run yet."
            if msg_format:
                reply = chat.answer(history, context)
                return history + [{"role": "assistant", "content": reply}]
            # tuple format: last turn is [user_msg, None]
            conv = []
            for turn in history:
                if turn[0]:
                    conv.append({"role": "user", "content": turn[0]})
                if turn[1]:
                    conv.append({"role": "assistant", "content": turn[1]})
            history[-1][1] = chat.answer(conv, context)
            return history

        def _enable_chat():
            return (gr.update(visible=True, interactive=True),
                    gr.update(visible=True, interactive=True))

        # One uploader for PNG/JPG/DICOM: on upload, show the preview, hide the (now-redundant)
        # uploader, reveal "Change image", and enable Analyze. The uploader keeps its filepath
        # value while hidden, so Analyze still receives it.
        def _on_upload(path):
            arr = _load_any(path)
            loaded = arr is not None
            return (gr.update(value=arr, visible=loaded),   # preview: only when a file is loaded
                    gr.update(interactive=loaded),          # Analyze: enabled only when loaded
                    gr.update(visible=not loaded),          # uploader: hidden once a file is loaded
                    gr.update(visible=loaded))              # "Change image": shown once loaded
        upload.change(_on_upload, upload, [preview, btn, upload, change_btn])

        def _reset_upload():                                # bring the uploader back to pick another
            return (gr.update(value=None, visible=True),    # uploader visible + cleared
                    gr.update(value=None, visible=False),   # preview cleared + hidden
                    gr.update(interactive=False),           # Analyze disabled again
                    gr.update(visible=False))               # hide "Change image"
        change_btn.click(_reset_upload, None, [upload, preview, btn, change_btn])

        btn.click(ui_analyze, [upload],
                  [out_img, out_scores, chatbot, ctx, download]).then(
            _enable_chat, None, [question, download])
        question.submit(add_user, [question, chatbot], [question, chatbot]).then(
            bot_reply, [chatbot, ctx], [chatbot])
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(share=os.environ.get("XRAY_SHARE", "0") == "1")
