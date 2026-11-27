"""Hugging Face Spaces entry point.

HF Spaces (sdk: gradio) runs this file and serves the Gradio UI defined in app/app.py.
Named `main.py` (not `app.py`) to avoid colliding with the `app/` package.
Locally, prefer `python -m app.app`; this file is just for the Space.
"""
try:
    import spaces  # noqa: F401  — import before app.app so ZeroGPU can defer GPU work
except Exception:
    pass

from app.app import demo

demo.launch()
