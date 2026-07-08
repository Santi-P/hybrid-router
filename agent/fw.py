"""Fireworks client: env-driven config, model picking, per-call usage logging.

All three env vars are injected by the judging harness at evaluation time:
FIREWORKS_API_KEY, FIREWORKS_BASE_URL, ALLOWED_MODELS. Never hardcode them.
"""

import json
import os
import re
import threading
import time

from openai import OpenAI

_client = None
_client_lock = threading.Lock()
_log_lock = threading.Lock()


def _get_client() -> OpenAI:
    global _client
    with _client_lock:
        if _client is None:
            _client = OpenAI(
                api_key=os.environ["FIREWORKS_API_KEY"],
                base_url=os.environ["FIREWORKS_BASE_URL"],
            )
        return _client


def allowed_models() -> list[str]:
    return [m.strip() for m in os.environ["ALLOWED_MODELS"].split(",") if m.strip()]


def _param_count(model_id: str) -> float:
    """Best-effort parameter count in billions, parsed from the model id.

    Handles e.g. llama-v3p1-8b, qwen2p5-72b, mixtral-8x7b. Unknown -> inf so
    unparseable models are treated as 'large'.
    """
    mid = model_id.lower()
    moe = re.search(r"(\d+)x(\d+(?:p\d+)?)b", mid)
    if moe:
        return int(moe.group(1)) * float(moe.group(2).replace("p", "."))
    sizes = [float(s.replace("p", ".")) for s in re.findall(r"(\d+(?:p\d+)?)b", mid)]
    return max(sizes) if sizes else float("inf")


def pick_model(tier: str) -> str:
    ranked = sorted(allowed_models(), key=_param_count)
    return ranked[0] if tier == "small" else ranked[-1]


def chat(prompt: str, system: str, max_tokens: int, tier: str | None = None,
         model: str | None = None, meta: dict | None = None, retries: int = 3) -> str:
    model = model or pick_model(tier)
    # Reasoning models spend completion tokens on hidden thinking before any
    # visible text. MAX_TOKENS_PAD keeps answers from truncating on such
    # models (dev stand-ins are all reasoners); REASONING_EFFORT=low reins the
    # thinking in where the model supports it. Tune both per allowed-models list.
    max_tokens += int(os.environ.get("MAX_TOKENS_PAD", "0"))
    extra_body = {}
    if os.environ.get("REASONING_EFFORT"):
        extra_body["reasoning_effort"] = os.environ["REASONING_EFFORT"]
    last_err = None
    for attempt in range(retries):
        try:
            resp = _get_client().chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=0,
                extra_body=extra_body,
            )
            _log_usage(model, resp, meta)
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise last_err


def _log_usage(model: str, resp, meta: dict | None) -> None:
    """Append per-call token usage to LOG_FILE (local experiments only)."""
    log_file = os.environ.get("LOG_FILE")
    if not log_file:
        return
    usage = resp.usage
    entry = {
        "model": model,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        **(meta or {}),
    }
    with _log_lock:
        with open(log_file, "a") as f:
            f.write(json.dumps(entry) + "\n")
