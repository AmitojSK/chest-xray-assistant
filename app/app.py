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
    """Render a full PDF report (probabilities, tiers, locations, drafted text); return its path."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos  # multi_cell: return to left margin, next line

    scores, structured = r["scores"], r["structured"]
    tiers = {d["finding"]: d["tier"] for d in structured["detected"]}

    def tx(s):  # core PDF fonts are latin-1; drop anything outside it
        return str(s).encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Chest X-ray Analysis - Detailed Report", ln=1)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 5, tx(f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}"), ln=1)
    pdf.cell(0, 5, tx(f"Model: {'fine-tuned' if analyzer.fine_tuned else 'generic'} "
                      f"DenseNet-121, {analyzer.img_size}px - per-finding detection thresholds"),
             ln=1)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Per-finding probabilities", ln=1)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(235, 235, 235)
    pdf.cell(95, 7, "Finding", border=1, fill=True)
    pdf.cell(40, 7, "Probability", border=1, fill=True, align="C")
    pdf.cell(40, 7, "Tier", border=1, fill=True, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    for k, v in sorted(scores.items(), key=lambda kv: -kv[1]):
        pdf.cell(95, 7, tx(k), border=1)
        pdf.cell(40, 7, f"{v:.0%}", border=1, align="C")
        pdf.cell(40, 7, tx(tiers.get(k, "-")), border=1, align="C")
        pdf.ln()
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Detected findings (above threshold)", ln=1)
    pdf.set_font("Helvetica", "", 10)
    if structured["detected"]:
        for d in structured["detected"]:
            pdf.multi_cell(0, 6, tx(f"- {d['finding']}: {d['tier']}, {d['probability']:.0%}, "
                                    f"{d.get('location', 'n/a')}"),
                           new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.cell(0, 6, "- None above threshold.", ln=1)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Drafted report", ln=1)
    pdf.set_font("Courier", "", 9)
    for line in r["report"].split("\n"):
        pdf.multi_cell(0, 5, tx(line) if line.strip() else " ",
                       new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(0, 5, "Educational use only; not a diagnosis. "
                         "Requires review by a qualified radiologist.",
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    path = os.path.join(tempfile.gettempdir(), "chest_xray_detailed_report.pdf")
    pdf.output(path)
    return path


def build_demo():
    css = (".ask-box button {background: var(--button-primary-background-fill) !important; "
           "color: var(--button-primary-text-color) !important; "
           "border-color: var(--button-primary-border-color) !important;}"
           # Keep ONE scrollbar in the chat. The chatbot's outer .block (#xray-chat) is pinned to a
           # fixed height with overflow-y:auto; while streaming, Gradio's "processing" progress bar
           # briefly makes that outer block overflow too, so a SECOND scrollbar appears on top of the
           # message list's own (.bubble-wrap) and vanishes when the answer lands. Hiding the outer
           # block's overflow leaves .bubble-wrap as the single scroller (verified on Gradio 6.32).
           " #xray-chat {overflow: hidden !important;}")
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
        # Holds just what the detailed PDF needs (scores/structured/report). Analyze fills it;
        # the Download button renders the PDF from it on demand, so Analyze does no PDF work.
        report_data = gr.State()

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
                chatbot = gr.Chatbot(type="messages", height=420, label="Assistant",
                                     autoscroll=True, elem_id="xray-chat")
                msg_format = True
            else:
                chatbot = gr.Chatbot(height=420, label="Assistant", autoscroll=True,
                                     elem_id="xray-chat")
                msg_format = _gr_major >= 5       # v6 defaults to messages; <4 uses tuples
            question = gr.Textbox(
                show_label=False, interactive=False, visible=False, lines=1, max_lines=4,
                submit_btn="Ask", stop_btn=False, elem_classes=["ask-box"],
                placeholder="Ask about the findings, e.g. 'What is pneumothorax?'")
            download = gr.DownloadButton("Download detailed report (PDF)",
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
            # Keep only what the detailed PDF needs; the PDF is built on demand when the user
            # clicks Download, so Analyze stays fast and does no report rendering.
            data = {"scores": r["scores"], "structured": r["structured"], "report": r["report"]}
            return r["overlay"], label_scores, seed, r["context"], data

        def add_user(message, history):
            # Step 1: immediately show the user's message and clear the input.
            if not message or not message.strip():
                return message, history
            history = history or []
            if msg_format:
                return "", history + [{"role": "user", "content": message}]
            return "", history + [[message, None]]

        def bot_reply(history, context):
            # Step 2: STREAM the answer token-by-token (yielding growing history), so the
            # chat fills in progressively and the view scrolls with it instead of jumping.
            history = history or []
            if not history:
                yield history
                return
            context = context or "No analysis has been run yet."
            if msg_format:
                history = history + [{"role": "assistant", "content": ""}]
                for partial in chat.answer_stream(history[:-1], context):
                    history[-1]["content"] = partial
                    yield history
                if not history[-1]["content"]:
                    history[-1]["content"] = "Sorry, I couldn't produce an answer."
                    yield history
                return
            # tuple format: last turn is [user_msg, None]
            conv = []
            for turn in history:
                if turn[0]:
                    conv.append({"role": "user", "content": turn[0]})
                if turn[1]:
                    conv.append({"role": "assistant", "content": turn[1]})
            for partial in chat.answer_stream(conv, context):
                history[-1][1] = partial
                yield history

        def _enable_chat():                                 # reveal question box + download after analysis
            return (gr.update(visible=True, interactive=True),   # question
                    gr.update(visible=True, interactive=True))   # download (builds PDF on click)

        def make_report(data):                              # build the PDF on demand (Download click)
            if not data:
                raise gr.Error("Run Analyze first to generate a report.")
            try:
                return write_detailed_report(data)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[detailed report PDF failed: {type(e).__name__}: {e}]", file=sys.stderr)
                raise gr.Error("Sorry - could not generate the PDF report.")

        # One uploader for PNG/JPG/DICOM: on upload, show the preview, hide the (now-redundant)
        # uploader, reveal "Change image", and enable Analyze. The uploader keeps its filepath
        # value while hidden, so Analyze still receives it.
        # Clearing a stale result: a new upload (or "Change image") wipes the heatmap,
        # findings, chat, context, and hides the question box + download, so nothing from
        # the previous image lingers until the user clicks Analyze again.
        _CLEARED = (None,                                   # out_img: clear heatmap
                    None,                                   # out_scores: clear findings
                    [],                                     # chatbot: clear chat
                    "",                                     # ctx: clear grounding context
                    None,                                   # report_data: drop stale PDF data
                    gr.update(value="", visible=False, interactive=False),    # question
                    gr.update(value=None, visible=False, interactive=False))  # download

        def _on_upload(path):
            arr = _load_any(path)
            loaded = arr is not None
            return (gr.update(value=arr, visible=loaded),   # preview: only when a file is loaded
                    gr.update(interactive=loaded),          # Analyze: enabled only when loaded
                    gr.update(visible=not loaded),          # uploader: hidden once a file is loaded
                    gr.update(visible=loaded),              # "Change image": shown once loaded
                    *_CLEARED)
        # Bind to `.upload` (fires only on a real user file pick), NOT `.change` (which also fires
        # on programmatic value resets). This is what lets "Change image" reset the uploader without
        # discarding the current result until the user actually loads a new image.
        upload.upload(_on_upload, upload,
                      [preview, btn, upload, change_btn,
                       out_img, out_scores, chatbot, ctx, report_data, question, download])

        def _reset_upload():                                # reveal a fresh uploader to pick a new image
            # Keep the current image/analysis/chat intact. Nothing is discarded here: the old
            # result stays until a NEW image actually loads (then _on_upload clears it). Resetting
            # the uploader value shows an empty drop zone, but because the load handler is bound to
            # `.upload` (user file picks only), this programmatic reset does NOT fire it - so a
            # cancelled file dialog changes nothing.
            return gr.update(value=None, visible=True)
        change_btn.click(_reset_upload, None, [upload])

        btn.click(ui_analyze, [upload],
                  [out_img, out_scores, chatbot, ctx, report_data]).then(
            _enable_chat, None, [question, download])
        # Download builds the PDF on click and serves it (no PDF work during Analyze).
        download.click(make_report, [report_data], [download])
        question.submit(add_user, [question, chatbot], [question, chatbot]).then(
            bot_reply, [chatbot, ctx], [chatbot])
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(share=os.environ.get("XRAY_SHARE", "0") == "1")
