#!/usr/bin/env bash
# Measure the API's resident memory with the deployed models, so that the set still fits Render Free (512 MB).
#
# 1. builds the image from deployed_models.txt, plus the model folders of [extra_models_dir] if given;
# 2. starts the API container and waits for /health;
# 3. predicts one title with each model, then reads the container's memory (docker stats --no-stream);
# 4. prints it and fails if it is above MEMORY_LIMIT_MB (default 400).
#
# Usage: scripts/check_memory.sh [extra_models_dir]
# Environment: MEMORY_LIMIT_MB (400), HOST_PORT (18000), HEALTH_TIMEOUT_S (300).
# Writes memory_mib=<value> to $GITHUB_OUTPUT and a line to $GITHUB_STEP_SUMMARY when they are set (GitHub Actions).
set -euo pipefail

limit=${MEMORY_LIMIT_MB:-400}
port=${HOST_PORT:-18000}
timeout=${HEALTH_TIMEOUT_S:-300}
root=$(cd "$(dirname "$0")/.." && pwd)
image=poc-nlp:memory-check
container=poc-nlp-memory-check-$$
api="http://localhost:$port"

docker build -t "$image" "$root"
if [ "$#" -ge 1 ] && [ -n "$1" ]; then
    extra=$(cd "$1" && pwd)
    echo "Adding the model folders of $extra: $(ls "$extra" | tr '\n' ' ')"
    docker build -t "$image-extra" -f - "$extra" <<DOCKERFILE
FROM $image
COPY --chown=app . /app/models/
DOCKERFILE
    image="$image-extra"
fi

trap 'docker rm -f "$container" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$container" -p "$port:8000" "$image" >/dev/null

echo "Waiting for $api/health (at most ${timeout}s)..."
deadline=$((SECONDS + timeout))
until health=$(curl -fsS "$api/health" 2>/dev/null); do
    if [ "$(docker inspect -f '{{.State.Running}}' "$container")" != "true" ] || [ "$SECONDS" -ge "$deadline" ]; then
        echo "error: the API did not become healthy" >&2
        docker logs "$container" >&2
        exit 1
    fi
    sleep 2
done

# /health: {"status":"ok","models":["a","b"],...}; model names hold no comma nor quote
models=$(echo "$health" | sed -E 's/.*"models":\[([^]]*)\].*/\1/' | tr -d '"' | tr ',' ' ')
for model in $models; do
    curl -fsS -X POST "$api/predict?model=$model" -H "Content-Type: application/json" \
        -d '{"title": "How do I parse JSON in Python?"}' >/dev/null
    echo "Predicted one title with $model"
done

# MemUsage (the container's memory use, as Render counts it) looks like "123.4MiB / 7.6GiB"
usage=$(docker stats --no-stream --format '{{.MemUsage}}' "$container" | cut -d/ -f1 | tr -d ' ')
memory_mib=$(echo "$usage" | awk '
    /GiB$/ { printf "%.0f", $0 * 1024; next }
    /MiB$/ { printf "%.0f", $0; next }
    /KiB$/ { printf "%.0f", $0 / 1024; next }
    /B$/   { printf "%.0f", $0 / 1048576; next }
')

if [ -z "$memory_mib" ]; then
    echo "error: cannot read the container's memory from docker stats: '$usage'" >&2
    exit 1
fi

verdict="OK"
[ "$memory_mib" -le "$limit" ] || verdict="ABOVE THE LIMIT"
line="API resident memory with models [$models]: ${memory_mib} MiB (limit ${limit} MiB): $verdict"
echo "$line"
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "memory_mib=$memory_mib" >> "$GITHUB_OUTPUT"; fi
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then echo "$line" >> "$GITHUB_STEP_SUMMARY"; fi
[ "$verdict" = "OK" ]
