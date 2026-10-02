#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
service=smartcampus-engine.service
yolo_pose_model="pipeline/src/smartcampus/person/models/yolo26n-pose.pt"
yolo_pose_sha256="eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9"
yolo_pose_url="https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt"
minifas_model="pipeline/src/smartcampus/face/models/minifasnetv2.onnx"
minifas_sha256="b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907"
minifas_url="https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx"
was_active=0

if systemctl --user is-active --quiet "$service" 2>/dev/null; then
  was_active=1
  echo "Temporarily stopping $service for exclusive CUDA model preparation"
  systemctl --user stop "$service"
fi

restore_service() {
  if [[ "$was_active" == 1 ]]; then
    echo "Restarting $service"
    systemctl --user start "$service"
  fi
}
trap restore_service EXIT

cd "$repo_root"
test -f pipeline/src/smartcampus/person/models/yolo26n.pt || {
  echo "Missing pipeline/src/smartcampus/person/models/yolo26n.pt; deploy once with -WithModels." >&2
  exit 31
}
test -f pipeline/src/smartcampus/face/models/adaface_ir101_webface12m.pt || {
  echo "Missing pipeline/src/smartcampus/face/models/adaface_ir101_webface12m.pt; deploy once with -WithModels." >&2
  exit 32
}

prepare_anti_spoof="${SMARTCAMPUS_PREPARE_ANTI_SPOOF:-}"
if [[ -z "$prepare_anti_spoof" ]]; then
  prepare_anti_spoof=$(
    .venv/bin/python -c \
      'import json; print("1" if json.load(open("config.json", encoding="utf-8"))["anti_spoof"]["enabled"] else "0")'
  )
fi
if [[ "$prepare_anti_spoof" != 0 && "$prepare_anti_spoof" != 1 ]]; then
  echo "SMARTCAMPUS_PREPARE_ANTI_SPOOF must be 0 or 1" >&2
  exit 40
fi

ensure_yolo_pose_model() {
  if [[ -f "$yolo_pose_model" ]]; then
    echo "$yolo_pose_sha256  $yolo_pose_model" | sha256sum --check --status || {
      echo "Existing YOLO pose artifact failed SHA-256 verification: $yolo_pose_model" >&2
      exit 33
    }
    return
  fi

  local temp_file
  mkdir -p "$(dirname "$yolo_pose_model")"
  temp_file="$(mktemp "$(dirname "$yolo_pose_model")/.yolo-pose.XXXXXX")"
  echo "Downloading verified YOLO26n-pose production artifact"
  curl --fail --location --silent --show-error "$yolo_pose_url" --output "$temp_file"
  echo "$yolo_pose_sha256  $temp_file" | sha256sum --check --status || {
    rm -f "$temp_file"
    echo "Downloaded YOLO pose artifact failed SHA-256 verification" >&2
    exit 34
  }
  install -m 0644 "$temp_file" "$yolo_pose_model"
  rm -f "$temp_file"
}

ensure_minifas_model() {
  if [[ -f "$minifas_model" ]]; then
    echo "$minifas_sha256  $minifas_model" | sha256sum --check --status || {
      echo "Existing MiniFASNetV2 artifact failed SHA-256 verification: $minifas_model" >&2
      exit 38
    }
    return
  fi

  local temp_file
  mkdir -p "$(dirname "$minifas_model")"
  temp_file="$(mktemp "$(dirname "$minifas_model")/.minifas.XXXXXX")"
  echo "Downloading verified MiniFASNetV2 anti-spoof artifact"
  curl --fail --location --silent --show-error "$minifas_url" --output "$temp_file"
  echo "$minifas_sha256  $temp_file" | sha256sum --check --status || {
    rm -f "$temp_file"
    echo "Downloaded MiniFASNetV2 artifact failed SHA-256 verification" >&2
    exit 39
  }
  install -m 0644 "$temp_file" "$minifas_model"
  rm -f "$temp_file"
}

ensure_yolo_pose_model
.venv/bin/python jetson/deploy/prepare_adaface_engine.py
if [[ "$prepare_anti_spoof" == 1 ]]; then
  ensure_minifas_model
  .venv/bin/python jetson/deploy/prepare_minifas_engine.py
else
  echo "Skipping disabled MiniFAS anti-spoof artifacts"
fi
.venv/bin/python jetson/deploy/prepare_yolo_engine.py \
  --task detect \
  --output yolo26n.engine
.venv/bin/python jetson/deploy/prepare_yolo_engine.py \
  --task pose \
  --model "$yolo_pose_model" \
  --output yolo26n-pose.engine

trap - EXIT
restore_service
