#!/usr/bin/env bash
set -euo pipefail

# Zero-token daily pipeline:
#   1. Train 3-seed SmallRegMLP(48->24) ensemble on all deduplicated training/data/*.zip
#   2. Run local unit tests
#   3. Pack & deploy to Alibaba Cloud ECS (101.201.238.219), run remote tests, restart & verify /health
#
# Usage:
#   ./scripts/daily_train_deploy.sh               # full train + test + deploy
#   ./scripts/daily_train_deploy.sh --train-only  # train + local test only
#   ./scripts/daily_train_deploy.sh --deploy-only # local test + deploy current q_net_best.json

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="full"
WORKERS=6
SEEDS=3
TAG="daily_$(date +%m%d_%H%M)"
ECS_HOST="${ECS_HOST:-root@101.201.238.219}"
ECS_DIR="${ECS_DIR:-/opt/guandan-ai}"
KEY_PATH="${ECS_KEY_PATH:-$HOME/.ssh/guandan_ecs.pem}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --train-only)  MODE="train"; shift ;;
    --deploy-only) MODE="deploy"; shift ;;
    --workers)     WORKERS="$2"; shift 2 ;;
    --seeds)       SEEDS="$2"; shift 2 ;;
    --tag)         TAG="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

mkdir -p training/logs

if [[ "$MODE" == "full" || "$MODE" == "train" ]]; then
  shopt -s nullglob
  ZIPS=(training/data/*.zip)
  shopt -u nullglob
  if [[ ${#ZIPS[@]} -eq 0 ]]; then
    echo "ERROR: No .zip exports found in training/data/" >&2
    exit 1
  fi

  LOG_FILE="training/logs/train_${TAG}.log"
  echo "=== [1/4] Training (${#ZIPS[@]} zip files, workers=${WORKERS}, seeds=${SEEDS}, tag=${TAG}) ==="
  echo "Log: ${LOG_FILE}"
  python3 -u training/train_mlp_wave.py \
    --exports "${ZIPS[@]}" \
    --workers "$WORKERS" \
    --ensemble-seeds "$SEEDS" \
    --tag "$TAG" 2>&1 | tee "$LOG_FILE"

  echo ""
  echo "--- Training Summary (last 12 lines) ---"
  tail -n 12 "$LOG_FILE"
fi

echo ""
echo "=== [2/4] Local Unit Tests ==="
python3 -m unittest discover -s tests

if [[ "$MODE" == "train" ]]; then
  echo ""
  echo "Done (--train-only). Current model: guandan_ai/models/q_net_best.json"
  exit 0
fi

if [[ ! -f "$KEY_PATH" ]]; then
  echo "ERROR: SSH key not found at ${KEY_PATH} (set ECS_KEY_PATH to override)" >&2
  exit 1
fi

echo ""
echo "=== [3/4] Packing & Uploading to ${ECS_HOST} ==="
TAR_LOCAL="/tmp/guandan-ai-${TAG}.tar.gz"
trap 'rm -f "$TAR_LOCAL"' EXIT

COPYFILE_DISABLE=1 tar -czf "$TAR_LOCAL" \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.DS_Store' \
  --exclude='guandan_ai/models/q_net_bc*.json' \
  --exclude='guandan_ai/models/q_net_mlp*.json' \
  guandan_ai scripts tests

scp -i "$KEY_PATH" -o StrictHostKeyChecking=accept-new "$TAR_LOCAL" "${ECS_HOST}:/tmp/guandan-ai.tar.gz"

echo ""
echo "=== [4/4] Remote Extract, Unit Test, Restart & Health Check ==="
ssh -i "$KEY_PATH" -o StrictHostKeyChecking=accept-new "$ECS_HOST" bash -s -- "$ECS_DIR" <<'REMOTE'
set -euo pipefail
ECS_DIR="$1"
mkdir -p "$ECS_DIR"
tar -xzf /tmp/guandan-ai.tar.gz -C "$ECS_DIR"
rm -f /tmp/guandan-ai.tar.gz
cd "$ECS_DIR"
python3 -m unittest discover -s tests
systemctl restart guandan-a guandan-b
sleep 1
echo -n "Port 8000 (guandan-b): "
curl -fsS http://127.0.0.1:8000/health
echo ""
echo -n "Port 8001 (guandan-a): "
curl -fsS http://127.0.0.1:8001/health
echo ""
REMOTE

echo ""
echo "ALL DONE! Live ECS updated and healthy."
