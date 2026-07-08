"""Routing logic: classify the task, then answer it as cheaply as possible.

This is the main experimentation surface:
  - classify(): zero-token heuristic classifier over the 8 hackathon categories
  - ROUTES: per-category model tier, system prompt, and output-token budget
  - try_local() hook (agent/local_models.py): anything answered locally costs
    zero tokens toward the score
"""

import os
import random
import re

from agent import fw
from agent.code_check import verify_code_answer
from agent.local_models import try_local

# Categories whose answers can be verified for free by executing the code.
CODE_CATEGORIES = {"code_gen", "code_debug"}

# tier: "small" = smallest model in ALLOWED_MODELS, "large" = biggest.
# max_tokens caps output tokens (the other half of the score).
ROUTES = {
    "math": {
        "tier": "large", "max_tokens": 300,
        "system": "Solve step by step, briefly. End with the final numeric answer.",
    },
    "sentiment": {
        "tier": "small", "max_tokens": 80,
        "system": "Classify the sentiment as positive, negative, or mixed, with a one-sentence justification.",
    },
    "summary": {
        "tier": "small", "max_tokens": 120,
        "system": "Summarise faithfully. Follow any length or format constraint exactly.",
    },
    "ner": {
        "tier": "small", "max_tokens": 120,
        "system": "Extract the named entities and label each with its type (person, organization, location, date). No extra commentary.",
    },
    "code_debug": {
        "tier": "large", "max_tokens": 400,
        "system": "Identify the bug in one sentence, then give the corrected code.",
    },
    "code_gen": {
        "tier": "large", "max_tokens": 400,
        "system": "Write correct, well-structured code. Add at most two sentences of explanation.",
    },
    "logic": {
        "tier": "large", "max_tokens": 300,
        "system": "Work through the constraints carefully, then state the answer clearly.",
    },
    "factual": {
        "tier": "small", "max_tokens": 150,
        "system": "Answer accurately and concisely, in 1-3 sentences.",
    },
}

# First pattern that matches wins; order matters.
_PATTERNS = [
    ("sentiment", r"\bsentiment\b"),
    ("summary", r"\bsummari[sz]|\bcondense\b|\btl;?dr\b"),
    ("ner", r"named entit|\bentities\b|\bentity\b"),
    ("code_debug", r"has a bug|\b(find|fix)\b[^.]*\b(bug|error)\b|\bdebug\b"),
    ("code_gen", r"\bwrite (a |an )?\w* ?(function|class|program|script|method)\b|\bimplement\b"),
    ("math", r"\d+\s*%|\bpercent|\bhow (many|much)\b|\bcalculate\b|\bcompute\b"),
    ("logic", r"\beach own|\beach (has|have)\b|\bwho (owns|has)\b|\bexactly one\b|\bmust be\b[^.]*\bcannot\b"),
]


def classify(prompt: str) -> str:
    p = prompt.lower()
    for category, pattern in _PATTERNS:
        if re.search(pattern, p):
            return category
    return "factual"


def answer_task(prompt: str, task_id: str | None = None) -> str:
    # Plumbing-test mode: ignore routing, call a random allowed model per task.
    if os.environ.get("ROUTER_MODE") == "random":
        return fw.chat(
            prompt,
            system="Answer concisely.",
            max_tokens=300,
            model=random.choice(fw.allowed_models()),
            meta={"task_id": task_id, "category": "random"},
        )

    category = classify(prompt)

    # Local answers are free; code answers must additionally pass execution
    # (the local prompt asks for assert self-tests) or we escalate.
    local_answer = try_local(prompt, category)
    if local_answer is not None:
        if category not in CODE_CATEGORIES or verify_code_answer(local_answer):
            return local_answer

    route = ROUTES[category]
    return fw.chat(
        prompt,
        system=route["system"],
        tier=route["tier"],
        max_tokens=route["max_tokens"],
        meta={
            "task_id": task_id,
            "category": category,
            "escalated": local_answer is not None,
        },
    )
