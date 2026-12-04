#!/usr/bin/env bash
# First-time verification and EBS cache setup ON the AWS EC2 GPU instance.
# Run AFTER you manually launch and SSH into the EC2 instance (does NOT create any AWS resource).
#
# Usage (on EC2):
#   bash scripts/aws/bootstrap_ec2.sh [REPO_DIR] [VLLM_IMAGE]
set -euo pipefail

REPO_DIR="${1:-$HOME/testbed}"
VLLM_IMAGE="${2:-vllm/vllm-openai:v0.11.0}"

echo "=== 1. Check NVIDIA GPU driver ==="
command -v nvidia-smi >/dev/null || { echo "ERROR: nvidia-smi not found. Use Deep Learning Base GPU AMI."; exit 1; }
nvidia-smi

echo "=== 2. Check Docker & NVIDIA Container Toolkit ==="
command -v docker >/dev/null || { echo "ERROR: docker not found."; exit 1; }
docker compose version
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi

echo "=== 3. Prepare EBS directories (HF cache, LoRA adapters, results_v2) ==="
mkdir -p "$REPO_DIR/models" "$REPO_DIR/adapters" "$REPO_DIR/results_v2"
df -h "$REPO_DIR"

echo "=== 4. Verify .env permissions (never commit .env to public repo) ==="
if [ -f "$REPO_DIR/.env" ]; then
  chmod 600 "$REPO_DIR/.env"
  ls -l "$REPO_DIR/.env"
else
  echo "NOTE: $REPO_DIR/.env not found yet. Copy it from your Mac via scp and run: chmod 600 $REPO_DIR/.env"
fi

echo "=== 5. Verify temporary pinned vLLM image flags ($VLLM_IMAGE) ==="
echo "Checking --default-chat-template-kwargs and --tool-call-parser in $VLLM_IMAGE..."
HELP_OUT="$(docker run --rm --entrypoint vllm "$VLLM_IMAGE" serve --help || true)"
for flag in "--default-chat-template-kwargs" "--tool-call-parser"; do
  if echo "$HELP_OUT" | grep -q -- "$flag"; then
    echo "  PASS: $flag is supported by $VLLM_IMAGE"
  else
    echo "  WARN: $flag NOT found in $VLLM_IMAGE! Upgrade tag in docker/docker-compose.yml or rely on client extra_body."
  fi
done

echo
echo "Bootstrap check complete. Next steps:"
echo "  cd $REPO_DIR"
echo "  docker compose -f docker/docker-compose.yml --profile gpu up -d llm"
echo "  docker compose -f docker/docker-compose.yml logs -f llm"
echo "  docker compose -f docker/docker-compose.yml --env-file .env run --rm testbed python -B scripts/smoke_provider.py"
