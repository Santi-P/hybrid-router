# Judging VM is linux/amd64 — build with:
#   docker buildx build --platform linux/amd64 -t <image> --push .
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent ./agent

# Plumbing-test mode: calls a random model from ALLOWED_MODELS per task.
# Remove this line (or set to empty) for real submissions.
ENV ROUTER_MODE=random

# Reads /input/tasks.json, writes /output/results.json, exits 0 on success.
CMD ["python", "-m", "agent.main"]
