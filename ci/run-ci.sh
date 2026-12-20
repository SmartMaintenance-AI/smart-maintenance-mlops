#!/usr/bin/env bash

set -euo pipefail

IMAGE="${1:-smart-maintenance-mlops:ci}"
BASE_IMAGE="${IMAGE}-base"
CONTAINER="smartmaintenance-ci-$$-${RANDOM}"

MODEL_CONTEXT="$(mktemp -d)"

cleanup() {

    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

    docker image rm "$BASE_IMAGE" >/dev/null 2>&1 || true

    rm -rf -- "$MODEL_CONTEXT"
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

docker cp \
    "$CONTAINER:/app/api/model/champion.pkl" \
    "$MODEL_CONTEXT/champion.pkl"

docker cp \
    "$CONTAINER:/app/api/model/champion.json" \
    "$MODEL_CONTEXT/champion.json"


echo "=== Verification des fichiers exportes ==="

ls -lah "$MODEL_CONTEXT"

test -s "$MODEL_CONTEXT/champion.pkl"

test -s "$MODEL_CONTEXT/champion.json"

echo "Fichiers Champion presents"


echo "=== Construction de l image finale ==="

docker build \
    --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --label "org.opencontainers.image.source=https://github.com/SmartMaintenance-AI/smart-maintenance-mlops" \
    -t "$IMAGE" \
    -f - "$MODEL_CONTEXT" <<'DOCKERFILE'

ARG BASE_IMAGE

FROM ${BASE_IMAGE}

COPY champion.pkl /app/api/model/champion.pkl

COPY champion.json /app/api/model/champion.json

DOCKERFILE


echo "=== Verification du modele dans Docker ==="

docker run --rm \
    --entrypoint python \
    "$IMAGE" \
    -c "from pathlib import Path; p = Path('/app/api/model'); print(list(p.iterdir())); assert (p / 'champion.pkl').is_file(); assert (p / 'champion.json').is_file()"


echo "=== Verification de l image finale ==="

docker run --rm \
    -e CI_MODEL_REQUIRED=1 \
    --entrypoint python \
    "$IMAGE" \
    -m pytest tests/test_ci.py -v


echo "=== Pipeline CI termine avec succes ==="