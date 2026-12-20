#!/usr/bin/env bash

set -euo pipefail

IMAGE="${1:-smart-maintenance-mlops:ci}"
BASE_IMAGE="${IMAGE}-base"
CONTAINER="smartmaintenance-ci-$$-${RANDOM}"

cleanup() {
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    docker image rm "$BASE_IMAGE" >/dev/null 2>&1 || true
}

trap cleanup EXIT

echo "=== Installation des dependances ==="

docker build \
    -f docker/Dockerfile \
    -t "$BASE_IMAGE" .

echo "=== Entrainement et tests ==="

docker run \
    --name "$CONTAINER" \
    -e CI_MODEL_REQUIRED=1 \
    --entrypoint sh \
    "$BASE_IMAGE" \
    -c "python ci/entrainer_ci.py && python -m pytest tests/ -v"

echo "=== Recuperation du modele Champion ==="

mkdir -p api/model

docker cp \
    "$CONTAINER:/app/api/model/." \
    api/model/

echo "=== Construction de l image finale ==="

docker build \
    -f docker/Dockerfile \
    --label "org.opencontainers.image.source=https://github.com/SmartMaintenance-AI/smart-maintenance-mlops" \
    -t "$IMAGE" .

echo "=== Verification de l image finale ==="

docker run --rm \
    -e CI_MODEL_REQUIRED=1 \
    --entrypoint python \
    "$IMAGE" \
    -m pytest tests/test_ci.py -v

echo "=== Pipeline CI termine ==="