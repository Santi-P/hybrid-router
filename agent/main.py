"""Track 1 agent entrypoint.

Reads tasks from INPUT_FILE (default /input/tasks.json), answers each via the
router, writes OUTPUT_FILE (default /output/results.json), exits 0 on success.

INPUT_FILE / OUTPUT_FILE / LOG_FILE env overrides exist so the local harness
can run this exact module outside Docker.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from agent.router import answer_task

INPUT_FILE = os.environ.get("INPUT_FILE", "/input/tasks.json")
OUTPUT_FILE = os.environ.get("OUTPUT_FILE", "/output/results.json")
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "8"))


def main() -> int:
    with open(INPUT_FILE) as f:
        tasks = json.load(f)

    results = [None] * len(tasks)

    def run_one(i: int, task: dict) -> None:
        try:
            answer = answer_task(task["prompt"], task_id=task["task_id"])
        except Exception as e:  # never let one task sink the whole run
            print(f"[{task['task_id']}] failed: {e}", file=sys.stderr)
            answer = ""
        results[i] = {"task_id": task["task_id"], "answer": answer}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for i, task in enumerate(tasks):
            pool.submit(run_one, i, task)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
