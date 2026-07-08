# hybrid_router — AMD Hackathon Track 1

Smart router agent: answers 8 categories of NL tasks while minimizing tokens
sent through the Fireworks judging proxy. Score = total Fireworks tokens
(ascending rank), gated on LLM-judged accuracy.

## Layout

```
agent/            the code that ships in the Docker image
  main.py         reads /input/tasks.json, writes /output/results.json
  router.py       category classifier + per-category route table  ← experiment here
  fw.py           Fireworks client (env-driven), per-call token logging
  local_models.py zero-cost local model hook (stubbed)             ← and here
harness/          local dev tools (not shipped)
  run_practice.py runs the agent locally, prints per-task token costs
  judge.py        LLM-judge accuracy check, mimics the accuracy gate
data/practice_tasks.json
runs/             one directory per experiment (results + inference log)
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your Fireworks API key
```

## Experiment loop

```bash
make run     # answer practice tasks; prints token breakdown per task + total
make judge   # grade the latest run (accuracy gate simulation)
```

Each run lands in `runs/<timestamp>/` with `results.json` and
`inference_log.jsonl`, so you can diff token costs across router changes.

Knobs to experiment with:

- **`router.py` → `ROUTES`**: which model tier, output-token budget, and system
  prompt each category gets. Shorter system prompts = fewer input tokens.
- **`router.py` → `classify()`**: zero-token heuristic classifier. Keep it
  heuristic — a classification LLM call costs tokens on *every* task.
- **`local_models.py` → `try_local()`**: anything answered locally scores zero
  tokens. Grading VM is 4 GB RAM / 2 vCPU — a 2–3B 4-bit quantized model fits
  (e.g. llama-cpp-python + Qwen2.5-3B-Instruct Q4). A local-only submission is
  valid (`flagged: ZERO_API_CALLS` is not a failure).

## Docker (what actually gets judged)

```bash
make build       # linux/amd64 build (required — judging VM is amd64)
make docker-run  # full dress rehearsal: mounts /input + /output, uses .env
```

Push to a public registry when ready:

```bash
docker buildx build --platform linux/amd64 -t ghcr.io/<you>/hybrid-router:v1 --push .
```

## Rules checklist (from the participant guide)

- [ ] Reads env vars at runtime; no hardcoded key/base-url/model IDs, no bundled .env
- [ ] All Fireworks calls go through `FIREWORKS_BASE_URL`
- [ ] Only models from `ALLOWED_MODELS` (update `.env` with the real list on launch day)
- [ ] Valid `/output/results.json`, every task_id present, exit code 0
- [ ] < 10 min runtime, < 60 s startup, < 30 s per request, image < 10 GB compressed
- [ ] No hardcoded/cached answers — evaluation uses unseen variants
