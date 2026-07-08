"""Free, objective verification for the two code categories.

Code answers are the only ones we can mechanically check in-container:
extract the code block, then compile + execute it (with its asserts, if the
prompt asked for any) in a short-lived subprocess. A local answer that fails
verification gets escalated to Fireworks; nothing in here costs tokens.
"""

import re
import subprocess
import sys

CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)


def extract_python(answer: str) -> str | None:
    blocks = CODE_BLOCK.findall(answer)
    if blocks:
        return "\n\n".join(b.strip() for b in blocks)
    # Bare code with no fences (small models sometimes skip them)
    if re.search(r"^\s*def \w+", answer, re.M):
        return answer.strip()
    return None


def runs_clean(code: str, timeout: float = 5.0) -> bool:
    try:
        compile(code, "<answer>", "exec")
    except SyntaxError:
        return False
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            timeout=timeout,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def verify_code_answer(answer: str) -> bool:
    """True if the answer contains Python code that executes without error
    (including any assert self-tests the model was prompted to include)."""
    code = extract_python(answer)
    return code is not None and runs_clean(code)
