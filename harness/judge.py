#!/usr/bin/env python3
"""LLM-judge for local experiments: grades a run's results.json against the
tasks, mimicking the hackathon's accuracy gate.

Usage:
    python3 harness/judge.py                    # grade the latest run
    python3 harness/judge.py --run runs/20260708-101500
"""

import argparse
import json
import pathlib
import re
import sys
import os
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.run_practice import load_env_file  # noqa: E402
from openai import OpenAI  # noqa: E402

JUDGE_PROMPT = """You are a fast, decisive grader. Do not deliberate at length or \
second-guess yourself.

Task given to the assistant:
{task}

Assistant's answer:
{answer}

Does the answer correctly and adequately fulfill the task? Check factual
correctness, arithmetic, code correctness, and adherence to any format or
length constraints. Minor wording differences are fine. Give your verdict
immediately as a single JSON object and nothing else:
{{"pass": true or false, "reason": "<one short sentence>"}}"""


def latest_run() -> pathlib.Path:
    runs = sorted((ROOT / "runs").glob("*/results.json"))
    if not runs:
        sys.exit("No runs found — run `make run` first.")
    return runs[-1].parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=pathlib.Path, default=None)
    parser.add_argument("--tasks", default=str(ROOT / "data" / "practice_tasks.json"))
    args = parser.parse_args()

    env = {**load_env_file(ROOT / ".env"), **os.environ}
    judge_model = env.get("JUDGE_MODEL")
    if not env.get("FIREWORKS_API_KEY") or not judge_model:
        sys.exit("Set FIREWORKS_API_KEY and JUDGE_MODEL in .env to use the judge.")

    run_dir = args.run or latest_run()
    results = {r["task_id"]: r["answer"]
               for r in json.loads((run_dir / "results.json").read_text())}
    tasks = json.loads(pathlib.Path(args.tasks).read_text())

    client = OpenAI(api_key=env["FIREWORKS_API_KEY"], base_url=env["FIREWORKS_BASE_URL"])

    passed = 0
    print(f"Grading {run_dir} with {judge_model}\n")
    for task in tasks:
        answer = results.get(task["task_id"], "")
        resp = None
        for attempt in range(5):
            try:
                resp = client.chat.completions.create(
                    model=judge_model,
                    messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                        task=task["prompt"], answer=answer or "(no answer)")}],
                    max_tokens=1000,  # reasoning judges think before the JSON appears
                    temperature=0,
                    extra_body={"reasoning_effort": env.get("REASONING_EFFORT", "low")},
                )
                break
            except Exception as e:
                if attempt == 4:
                    raise
                wait = 15 * (attempt + 1)
                print(f"  retrying in {wait}s ({type(e).__name__})", file=sys.stderr)
                time.sleep(wait)
        raw = resp.choices[0].message.content or ""
        # Take the LAST JSON object: reasoning text may itself contain braces.
        matches = re.findall(r"\{[^{}]*\}", raw, re.S)
        verdict = {}
        for m in reversed(matches):
            try:
                verdict = json.loads(m)
                break
            except json.JSONDecodeError:
                continue
        ok = bool(verdict.get("pass"))
        passed += ok
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {task['task_id']}: {verdict.get('reason', raw[:120])}")

    print(f"\nAccuracy: {passed}/{len(tasks)} ({passed / len(tasks):.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
