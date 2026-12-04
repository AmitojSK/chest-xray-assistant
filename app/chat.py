"""Educational chat as a TOOL-USING AGENT, grounded in the current X-ray analysis.

Backends (chosen by XRAY_CHAT, default 'auto'):
  - 'claude' : an **agent** (Anthropic tool-calling). The LLM decides when to call tools:
       * search_medical_knowledge(query) — retrieve curated educational passages (RAG as a tool)
       * get_analysis_findings()         — read THIS image's AI analysis
  - 'local'  : a simpler grounded chat with the knowledge retrieved and injected (no tool loop).
  - 'off'    : a setup hint.

Strictly educational: explains findings and conditions in general terms, never diagnoses or
gives personalized medical advice.
"""
from __future__ import annotations

import os

SYSTEM = (
    "You are an educational assistant inside a chest X-ray analysis DEMO. A machine-learning "
    "model analyzed an X-ray and produced per-finding probabilities. Help the user understand "
    "those results and learn about chest conditions in plain language.\n"
    "RULES:\n"
    "- This is an educational demo, NOT a medical diagnosis. Say so whenever the user asks "
    "whether they have a condition or what they should do.\n"
    "- Do NOT give personalized medical advice, treatment, medication, or urgency/triage "
    "decisions. For anything about their own health, tell them to consult a qualified clinician.\n"
    "- The probabilities are uncertain AI estimates, not confirmed findings; describe them so.\n"
    "- Discuss only the detected findings plus general education; never claim a finding is "
    "definitely present or absent.\n"
    "- Be concise, clear, and calm; avoid alarming language."
)

CLAUDE_MODEL = os.environ.get("XRAY_CLAUDE_MODEL", "claude-opus-5-5")
# Local ('local' backend) chat LLM — lazy-loaded Qwen; only used when XRAY_CHAT=local.
LOCAL_LLM_ID = os.environ.get("XRAY_LOCAL_LLM_ID", "Qwen/Qwen2.5-3B-Instruct")
_tok = _llm = None


def _ensure_local_llm():
    """Lazy-load the local chat LLM (Qwen) for the 'local' backend."""
    global _tok, _llm
    if _llm is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(LOCAL_LLM_ID)
        _llm = AutoModelForCausalLM.from_pretrained(LOCAL_LLM_ID, torch_dtype="auto",
                                                    device_map="auto")
    return _tok, _llm

# Tools the agent may call.
TOOLS = [
    {
        "name": "search_medical_knowledge",
        "description": "Look up curated educational reference text about a chest X-ray finding or "
                       "condition (e.g. 'pneumothorax', 'causes of pleural effusion'). Use this for "
                       "factual questions about what a condition is, how it appears on an X-ray, or "
                       "its causes.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string",
                                     "description": "the condition or topic to look up"}},
            "required": ["query"],
        },
    },
    {
        "name": "get_analysis_findings",
        "description": "Return the current chest X-ray's AI analysis for THIS image: per-finding "
                       "probabilities, confidence tiers, locations, and the drafted report. Use "
                       "this to answer questions about the user's specific result.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]


def build_context(scores: dict, structured: dict, report: str) -> str:
    """Summarize the current analysis for grounding the chat/agent."""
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
    if os.environ.get("ANTHROPIC_API_KEY"):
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


def _dispatch(name: str, tool_input: dict, context: str) -> str:
    """Execute a tool the agent requested."""
    if name == "search_medical_knowledge":
        from app import knowledge
        return knowledge.retrieve(str(tool_input.get("query", "")), k=3) \
            or "No reference found for that topic."
    if name == "get_analysis_findings":
        return context or "No analysis is available yet."
    return f"Unknown tool: {name}"


def _claude_agent_stream(history: list[dict], context: str):
    """Tool-using agent loop over the Anthropic Messages API, STREAMING the answer.

    Yields the answer-so-far (cumulative) as tokens arrive, so the UI can render it
    progressively. Tool-use rounds run silently between text; the final text streams.
    """
    import anthropic
    client = anthropic.Anthropic()
    system = (SYSTEM
              + "\n\nCURRENT ANALYSIS (AI output for this image, not a diagnosis):\n"
              + (context or "none")
              + "\n\nYou can call tools: `search_medical_knowledge` for factual questions about "
                "conditions, and `get_analysis_findings` to re-read this image's analysis. Prefer "
                "facts from the tools over your own memory.")
    messages = [dict(m) for m in history]
    full = ""
    for _ in range(4):                                   # cap tool-use rounds
        with client.messages.stream(model=CLAUDE_MODEL, max_tokens=1024,
                                     system=system, messages=messages, tools=TOOLS) as stream:
            round_text = ""
            for delta in stream.text_stream:
                round_text += delta
                yield full + round_text                  # cumulative: grows as it streams
            resp = stream.get_final_message()
        full += round_text
        if resp.stop_reason == "refusal":
            yield ("I can't help with that request. For concerns about your own health, "
                   "please consult a qualified clinician.")
            return
        if resp.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for b in resp.content:
                if getattr(b, "type", None) == "tool_use":
                    results.append({"type": "tool_result", "tool_use_id": b.id,
                                    "content": _dispatch(b.name, b.input, context)})
            messages.append({"role": "user", "content": results})
            continue
        break
    if not full.strip():
        yield "Sorry, I couldn't produce an answer."


def _local_answer(history: list[dict], context: str) -> str:
    import torch
    tok, llm = _ensure_local_llm()
    messages = [{"role": "system",
                 "content": SYSTEM + "\n\nCURRENT ANALYSIS:\n" + context}] + history
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(llm.device)
    with torch.no_grad():
        gen = llm.generate(**inputs, max_new_tokens=400, do_sample=False)
    return tok.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def answer_stream(history: list[dict], context: str):
    """Yield the answer to the latest user turn (cumulative), grounded in `context`.

    Each yield is the full answer-so-far, so a UI can stream it. The Claude backend
    streams token-by-token; the local backend yields once (it isn't token-streamed).
    """
    # Gradio 6 message dicts carry extra keys (metadata, options); the Anthropic API
    # permits only role/content per message, so keep just those (fixes a 400:
    # "messages.0.metadata: Extra inputs are not permitted").
    hist = [{"role": m["role"], "content": m["content"]} for m in history]
    while hist and hist[0].get("role") == "assistant":   # Claude needs a user-first history
        hist = hist[1:]
    if not hist:
        yield "Please type a question about the findings."
        return
    b = _backend()
    try:
        if b == "claude":
            yield from _claude_agent_stream(hist, context)
            return
        if b == "local":
            # The local backend has no tool loop, so retrieve + inject the knowledge (RAG).
            from app import knowledge
            last_user = next((m.get("content", "") for m in reversed(hist)
                              if m.get("role") == "user"), "")
            in_analysis = [t for t in knowledge.KNOWLEDGE if t.lower() in (context or "").lower()]
            refs = knowledge.retrieve(last_user, in_analysis)
            ctx = context + (f"\n\nREFERENCE MATERIAL (educational):\n{refs}" if refs else "")
            yield _local_answer(hist, ctx)
            return
    except Exception as e:
        yield f"[chat unavailable: {type(e).__name__}: {e}]"
        return
    yield ("Chat needs an LLM backend. Set XRAY_CHAT=claude with an Anthropic API key "
           "(ANTHROPIC_API_KEY) for the tool-using agent, or XRAY_CHAT=local after "
           "`pip install transformers accelerate`.")


def answer(history: list[dict], context: str) -> str:
    """Non-streaming convenience: the final answer (consumes `answer_stream`)."""
    final = ""
    for chunk in answer_stream(history, context):
        final = chunk
    return final
