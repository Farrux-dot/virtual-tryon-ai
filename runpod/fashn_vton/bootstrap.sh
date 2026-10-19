#!/usr/bin/env bash
# Prepare the pinned FASHN VTON v1.5 runtime on persistent RunPod storage.
# This script installs/downloads only when the user starts the approved GPU milestone.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="$SCRIPT_DIR/manifest.json"
REQUIREMENTS="$SCRIPT_DIR/requirements.runtime.txt"
ROOT="${FASHN_EVAL_ROOT:-/workspace/fashn-vton-eval}"
SOURCE_DIR="$ROOT/source-7c0f10af"
VENV_DIR="$ROOT/venv-py311-cu124"
WEIGHTS_DIR="$ROOT/weights"
CACHE_DIR="$ROOT/cache"
LOG_DIR="$ROOT/logs"
RUN_ID="setup-$(date -u +%Y%m%dT%H%M%SZ)"

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/$RUN_ID.log"
STATUS_FILE="$LOG_DIR/$RUN_ID.status.jsonl"
exec > >(tee -a "$LOG_FILE") 2>&1

status() {
  local state="$1"
  local next_action="$2"
  printf '{"utc":"%s","run_id":"%s","candidate":"fashn-vton-1.5","status":"%s","next_action":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$RUN_ID" "$state" "$next_action" | tee -a "$STATUS_FILE"
}

fail_preflight() {
  local message="$1"
  echo "ERROR: $message"
  status "blocked" "Stop the Pod and review $LOG_FILE before changing anything."
  exit 2
}

on_error() {
  local rc=$?
  status "failed" "Read $LOG_FILE; do not reinstall blindly."
  exit "$rc"
}
trap on_error ERR
trap 'status "checkpointed" "Interrupted; preserve the log and rerun only after review."; exit 130' INT TERM

status "queued" "Run fail-fast hardware and storage checks."

[[ -d /workspace ]] || fail_preflight "/workspace is not mounted."
command -v git >/dev/null || fail_preflight "git is missing."
command -v nvidia-smi >/dev/null || fail_preflight "nvidia-smi is missing."
command -v python3.11 >/dev/null || {
  fail_preflight "Python 3.11 is required. Do not modify the base image during a paid run."
}

AVAILABLE_GIB="$(df --output=avail -BG /workspace | tail -n 1 | tr -dc '0-9')"
[[ -n "$AVAILABLE_GIB" && "$AVAILABLE_GIB" -ge 25 ]] || {
  fail_preflight "/workspace needs at least 25 GiB free; found ${AVAILABLE_GIB:-unknown} GiB."
}

GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
echo "GPU: $GPU_LINE"
[[ "$GPU_LINE" == *"4090"* ]] || {
  fail_preflight "Expected NVIDIA GeForce RTX 4090."
}

mkdir -p "$ROOT" "$CACHE_DIR/pip" "$CACHE_DIR/huggingface" "$ROOT/runs" "$ROOT/private-inputs"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export HF_HOME="$CACHE_DIR/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1

status "started" "Create the isolated pinned environment."

if [[ ! -d "$SOURCE_DIR/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/fashn-AI/fashn-vton-1.5.git "$SOURCE_DIR"
  git -C "$SOURCE_DIR" fetch --depth 1 origin 7c0f10af3f91ad4048fe9729c470a13ef905d25a
  git -C "$SOURCE_DIR" checkout --detach 7c0f10af3f91ad4048fe9729c470a13ef905d25a
else
  CURRENT_REVISION="$(git -C "$SOURCE_DIR" rev-parse HEAD)"
  [[ "$CURRENT_REVISION" == "7c0f10af3f91ad4048fe9729c470a13ef905d25a" ]] || {
    fail_preflight "Existing source directory is at $CURRENT_REVISION, not the pinned revision."
  }
  status "recovered" "Pinned source already exists; verify or resume the environment without deleting it."
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  python3.11 -m venv "$VENV_DIR"
else
  status "recovered" "Persistent virtual environment found; recheck exact pins and continue."
fi

PYTHON="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"
"$PYTHON" -m pip install --upgrade pip==24.2 setuptools==75.2.0 wheel==0.44.0
"$PIP" install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
"$PIP" install -r "$REQUIREMENTS"
"$PIP" install --no-deps --no-build-isolation -e "$SOURCE_DIR"
"$PYTHON" -m pip check

"$PYTHON" "$SCRIPT_DIR/verify_environment.py" | tee "$LOG_DIR/$RUN_ID.environment-before-download.json"

status "checkpointed" "Environment passed; download and verify pinned public checkpoints."
"$PYTHON" "$SCRIPT_DIR/download_assets.py" --weights-dir "$WEIGHTS_DIR" --manifest "$MANIFEST"
"$PYTHON" "$SCRIPT_DIR/verify_environment.py" --weights-dir "$WEIGHTS_DIR" \
  | tee "$LOG_DIR/$RUN_ID.environment-after-download.json"

"$PYTHON" -m pip freeze --all > "$LOG_DIR/$RUN_ID.pip-freeze.txt"
git -C "$SOURCE_DIR" status --short --branch > "$LOG_DIR/$RUN_ID.source-status.txt"
cp "$MANIFEST" "$LOG_DIR/$RUN_ID.manifest.json"
cp "$REQUIREMENTS" "$LOG_DIR/$RUN_ID.requirements.runtime.txt"

cat > "$ROOT/activate.sh" <<EOF
export FASHN_EVAL_ROOT="$ROOT"
export HF_HOME="$CACHE_DIR/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
source "$VENV_DIR/bin/activate"
EOF

status "completed" "Stop the Pod or, if the execution milestone is approved, run the official smoke test."
echo "Prepared runtime: $ROOT"
echo "Next activation command: source $ROOT/activate.sh"

