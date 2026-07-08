"""Hook for local (zero-cost) models.

Anything answered here counts toward accuracy but adds ZERO tokens to the
score — local inference inside the container is explicitly allowed. To use it,
wire in e.g. llama-cpp-python with a small quantized model and return the
answer string; return None to fall through to Fireworks.

Grading VM constraints: 4 GB RAM, 2 vCPU, 10 GB compressed image, 10-minute
runtime. A 2-3B model at 4-bit quantization fits comfortably; 7B 4-bit fills
the whole RAM budget.
"""


def try_local(prompt: str, category: str) -> str | None:
    """Return an answer string, or None to fall through to Fireworks.

    For code categories ("code_gen", "code_debug"), prompt the model to end
    its fenced code block with 2-3 assert self-tests: the router executes the
    block via agent.code_check and escalates to Fireworks if it fails, so
    asserts are what make local code answers trustworthy. Asserts are free
    here; never ask the Fireworks models for them (they'd bill output tokens).
    """
    return None
