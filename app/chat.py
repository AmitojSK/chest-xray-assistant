"""Educational chat assistant grounded in the current X-ray analysis.

Backends (chosen by XRAY_CHAT, default 'auto'):
  - 'claude' : Anthropic API (best quality). Needs ANTHROPIC_API_KEY (or `ant auth login`).
  - 'local'  : the local transformers LLM (Qwen) reused from app.app (GPU recommended).
  - 'off'    : returns a setup hint.

The assistant is strictly educational: it explains the model's findings and chest
conditions in general terms, never gives personalized medical advice or a diagnosis.
"""
from __future__ import annotations

import os

SYSTEM = (
    "You are an educational assistant inside a chest X-ray analysis DEMO. A machine-learning "
    "model analyzed an X-ray and produced per-finding probabilities, shown to you below as "
    "CURRENT ANALYSIS. Help the user understand those results and learn about chest conditions "
    "(what they are, how they generally appear on an X-ray, common causes), in plain language.\n"
    "RULES:\n"
    "- This is an educational demo, NOT a medical diagnosis. Say so whenever the user asks "
    "whether they have a condition or what they should do.\n"
    "- Do NOT give personalized medical advice, treatment, medication, or urgency/triage "
    "decisions. For anything about their own health, tell them to consult a qualified clinician.\n"
    "- The probabilities are uncertain AI estimates, not confirmed findings; describe them so.\n"
    "- Discuss only the findings in CURRENT ANALYSIS plus general medical education; never claim "
    "a finding is definitely present or absent.\n"
    "- Be concise, clear, and calm; avoid alarming language."
)

CLAUDE_MODEL = os.environ.get("XRAY_CLAUDE_MODEL", "claude-opus-5-5")


def build_context(scores: dict, structured: dict, report: str) -> str:
    """Summarize the current analysis for grounding the chat."""
    lines = ["Per-finding probabilities (AI estimates):"]
    for k, v in sorted(scores.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {k}: {v:.0%}")
    det = structured.get("detected", [])
    lines.append("Findings above threshold: " +
                 (", ".join(f"{d['finding']} ({d['tier']})" for d in det) if det else "none"))
    lines.append("\nDrafted report:\n" + report)
    return "\n".join(lines)


def _backend() -> str:
    pref = os.environ.get("XRAY_CHAT", "auto").lower()
    if pref in ("off", "claude", "local"):
        return pref
    if os.environ.get("ANTHROPIC_API_KEY"):          # auto
        try:
            import anthropic  # noqa: F401
            return "claude"
        except Exception:
            pass
    try:
        import transformers  # noqa: F401
        return "local"
    except Exception:
        return "off"


def _claude_answer(history: list[dict], context: str) -> str:
    import anthropic
    client = anthropic.Anthropic()
    system = SYSTEM + "\n\nCURRENT ANALYSIS (AI model output, not a diagnosis):\n" + context
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=800,
        system=system,
        messages=history,          # list of {"role","content"}, ending with the user turn
    )
    if resp.stop_reason == "refusal":
        return ("I can't help with that request. For concerns about your own health, "
                "please consult a qualified clinician.")
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def _local_answer(history: list[dict], context: str) -> str:
    import torch
    from app.app import _ensure_llm        # reuse the already-loaded model
    tok, llm = _ensure_llm()
    messages = [{"role": "system",
                 "content": SYSTEM + "\n\nCURRENT ANALYSIS:\n" + context}] + history
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(llm.device)
    with torch.no_grad():
        gen = llm.generate(**inputs, max_new_tokens=400, do_sample=False)
    return tok.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def answer(history: list[dict], context: str) -> str:
    """Answer the latest user turn (history ends with it), grounded in `context`."""
    # The chat is seeded with the drafted report as an assistant message; Claude requires the
    # first message to be 'user', so drop any leading assistant turns.
    hist = list(history)
    while hist and hist[0].get("role") == "assistant":
        hist = hist[1:]
    if not hist:
        return "Please type a question about the findings."
    b = _backend()
    try:
        if b == "claude":
            return _claude_answer(hist, context)
        if b == "local":
            return _local_answer(hist, context)
    except Exception as e:                 # keep the UI alive on any backend error
        return f"[chat unavailable: {type(e).__name__}: {e}]"
    return ("Chat needs an LLM backend. Either set XRAY_CHAT=claude with an Anthropic API key "
            "(ANTHROPIC_API_KEY), or XRAY_CHAT=local after `pip install transformers accelerate` "
            "(a GPU is recommended).")
