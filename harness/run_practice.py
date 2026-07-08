#!/usr/bin/env python3
"""Run the agent locally against a task file, mimicking the judging harness.

Creates runs/<timestamp>/ with results.json and inference_log.jsonl, then
prints a per-task token breakdown and the total (the score metric).

Usage:
    python3 harness/run_practice.py                 # practice tasks
    python3 harness/run_practice.py --tasks my.json # custom task file
    python3 harness/run_practice.py --show          # also print answers
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]

REQUIRED_VARS = ("FIREWORKS_API_KEY", "FIREWORKS_BASE_URL", "ALLOWED_MODELS")


def load_env_file(path: pathlib.Path) -> dict:
    env = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip().strip("'\"")
    return env


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default=str(ROOT / "data" / "practice_tasks.json"))
    parser.add_argument("--show", action="store_true", help="print each answer")
    args = parser.parse_args()

    env = {**load_env_file(ROOT / ".env"), **os.environ}
    missing = [v for v in REQUIRED_VARS if not env.get(v)]
    if missing:
        sys.exit(f"Missing env vars: {', '.join(missing)} — copy .env.example to .env and fill them in.")

    run_dir = ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    results_file = run_dir / "results.json"
    log_file = run_dir / "inference_log.jsonl"

    env.update(
        INPUT_FILE=args.tasks,
        OUTPUT_FILE=str(results_file),
        LOG_FILE=str(log_file),
        PYTHONPATH=str(ROOT),
    )

    started = time.time()
    proc = subprocess.run([sys.executable, "-m", "agent.main"], cwd=ROOT, env=env)
    elapsed = time.time() - started

    print(f"\nAgent exit code: {proc.returncode}   wall time: {elapsed:.1f}s (limit: 600s)")
    if proc.returncode != 0:
        return proc.returncode

    # Token breakdown from the inference log
    calls = []
    if log_file.exists():
        calls = [json.loads(line) for line in log_file.read_text().splitlines()]

    if calls:
        print(f"\n{'task_id':<14} {'category':<11} {'model':<45} {'in':>6} {'out':>6}")
        total_in = total_out = 0
        for c in sorted(calls, key=lambda c: str(c.get("task_id"))):
            model_short = (c["model"] or "").split("/")[-1]
            pt, ct = c.get("prompt_tokens") or 0, c.get("completion_tokens") or 0
            total_in += pt
            total_out += ct
            print(f"{str(c.get('task_id')):<14} {str(c.get('category')):<11} {model_short:<45} {pt:>6} {ct:>6}")
        print(f"\nTOTAL Fireworks tokens: {total_in + total_out}  (in {total_in} / out {total_out})")
    else:
        print("\nNo Fireworks calls logged (all tasks answered locally, or agent failed silently).")

    if args.show and results_file.exists():
        for r in json.loads(results_file.read_text()):
            print(f"\n--- {r['task_id']} ---\n{r['answer']}")

    print(f"\nRun artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
