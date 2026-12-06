"""
Vision LLM via OpenRouter. Send the artifact image + prompt -> L-F-V JSON.

Key in env OPENROUTER_API_KEY (read from OPG-Live/.env if present). Any
OpenRouter vision model works; pass it with run_stage3.py --model. JSON is
forced via response_format. temperature=0 for metric consistency.

PROVIDER (env, optional): pin OpenRouter routing to one provider with no
fallback, e.g. PROVIDER=amazon-bedrock so calls bill to the user's own Bedrock
key (BYOK) instead of OpenRouter credit. Applied only to models that provider
serves (anthropic/*); others are routed normally.

`seed` is an OpenAI/Google parameter; Anthropic models do not accept it, so it
is only sent to non-Anthropic models. LAST_META records which model OpenRouter
actually served plus token usage, so every result row can carry provenance.
"""
import base64
import json
import os
import re

from openai import OpenAI

LAST_META = {}

# Model used for the thesis experiment and the demo. Override with env STAGE3_MODEL.
DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"


def _load_dotenv():
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    load_dotenv(os.path.join(repo_root, ".env"), override=False)


class Clients:
    """Lazy holder for both backends.

    anthropic/* models go DIRECT to the Anthropic API when ANTHROPIC_API_KEY is
    set (OpenRouter id 'anthropic/claude-sonnet-5.5' -> 'claude-sonnet-5-5').
    Everything else goes through OpenRouter (OPENROUTER_API_KEY).
    """

    def __init__(self):
        _load_dotenv()
        self._openrouter = None
        self._anthropic = None

    @property
    def openrouter(self):
        if self._openrouter is None:
            key = os.environ.get("OPENROUTER_API_KEY")
            if not key:
                raise RuntimeError("OPENROUTER_API_KEY not set (needed for non-Anthropic models)")
            self._openrouter = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)
        return self._openrouter

    @property
    def anthropic(self):
        if self._anthropic is None:
            import anthropic
            self._anthropic = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        return self._anthropic

    def direct_anthropic(self, model):
        return model.startswith("anthropic/") and bool(os.environ.get("ANTHROPIC_API_KEY"))


def get_client():
    return Clients()


def _anthropic_model_id(model):
    """'anthropic/claude-sonnet-5.5' -> 'claude-sonnet-5-5'."""
    return model.split("/", 1)[1].replace(".", "-")


def _explain_anthropic(client, prompt, image_path, model, max_tokens):
    """Direct Anthropic Messages API. No temperature: Claude Sonnet 5.5 rejects
    non-default sampling values. Thinking left at the model default (adaptive),
    matching what the OpenRouter route sent for the earlier rows."""
    b64 = base64.standard_b64encode(open(image_path, "rb").read()).decode("utf-8")
    r = client.anthropic.messages.create(
        model=_anthropic_model_id(model),
        max_tokens=max_tokens,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": prompt},
            ],
        }],
    )
    raw = "".join(b.text for b in r.content if b.type == "text")
    LAST_META.clear()
    LAST_META.update({
        "served_model": r.model,
        "provider": "anthropic-direct",
        "prompt_tokens": r.usage.input_tokens,
        "completion_tokens": r.usage.output_tokens,
        "finish_reason": r.stop_reason,
    })
    return _parse_json(raw), raw


def _data_url(path):
    b = base64.b64encode(open(path, "rb").read()).decode()
    return f"data:image/png;base64,{b}"


def _parse_json(raw):
    """Strict parse first; then strip ``` fences / leading prose as a fallback."""
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def explain(client, prompt, image_path, model="openai/gpt-4o", max_tokens=900):
    """Return (parsed_dict, raw_text). parsed_dict is None if JSON parsing fails."""
    if client.direct_anthropic(model):
        return _explain_anthropic(client, prompt, image_path, model, max_tokens)
    kwargs = dict(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": _data_url(image_path)}},
            ],
        }],
        max_tokens=max_tokens,
        temperature=0,   # deterministic-ish -> reproducible metrics across re-runs
        response_format={"type": "json_object"},
    )
    if not model.startswith("anthropic/"):
        kwargs["seed"] = 42
    provider = os.environ.get("PROVIDER", "").strip()
    if provider and model.startswith("anthropic/"):
        kwargs["extra_body"] = {"provider": {"order": [provider], "allow_fallbacks": False}}
    r = client.openrouter.chat.completions.create(**kwargs)
    raw = r.choices[0].message.content
    LAST_META.clear()
    LAST_META.update({
        "served_model": getattr(r, "model", None),
        "provider": (getattr(r, "model_extra", None) or {}).get("provider"),
        "prompt_tokens": getattr(r.usage, "prompt_tokens", None) if r.usage else None,
        "completion_tokens": getattr(r.usage, "completion_tokens", None) if r.usage else None,
        "finish_reason": r.choices[0].finish_reason,
    })
    return _parse_json(raw), raw
