#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
service=smartcampus-engine.service
rtmpose_model="pipeline/models/person/rtmpose-t-body7-256x192.onnx"
rtmpose_sha256="a6c2f6a3896a4d51131d14d7a80a3d08b50f559af5a58a45d5b098aef510a70f"
rtmpose_archive_url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip"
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
test -f pipeline/models/person/yolo26n.pt || {
  echo "Missing pipeline/models/person/yolo26n.pt; deploy once with -WithPipelineModels." >&2
  exit 31
}
test -f pipeline/models/face/adaface_ir101_webface12m.pt || {
  echo "Missing pipeline/models/face/adaface_ir101_webface12m.pt; deploy once with -WithPipelineModels." >&2
  exit 32
}

ensure_rtmpose_model() {
  if [[ -f "$rtmpose_model" ]]; then
    echo "$rtmpose_sha256  $rtmpose_model" | sha256sum --check --status || {
      echo "Existing RTMPose artifact failed SHA-256 verification: $rtmpose_model" >&2
      exit 33
    }
    return
  fi

  local temp_dir archive source
  temp_dir="$(mktemp -d)"
  archive="$temp_dir/rtmpose.zip"
  echo "Downloading verified RTMPose-T production artifact"
  curl --fail --location --silent --show-error "$rtmpose_archive_url" --output "$archive"
  unzip -q "$archive" -d "$temp_dir/extracted"
  source="$(find "$temp_dir/extracted" -type f -name end2end.onnx -print -quit)"
  test -n "$source" || {
    echo "RTMPose archive did not contain end2end.onnx" >&2
    exit 34
  }
  echo "$rtmpose_sha256  $source" | sha256sum --check --status || {
    echo "Downloaded RTMPose artifact failed SHA-256 verification" >&2
    exit 35
  }
  mkdir -p "$(dirname "$rtmpose_model")"
  install -m 0644 "$source" "$rtmpose_model"
  rm -rf "$temp_dir"
}

ensure_rtmpose_model
.venv/bin/python jetson/tools/jetson_prepare_adaface_engine.py
.venv/bin/python jetson/tools/jetson_prepare_yolo_engine.py \
  --task detect \
  --output yolo26n.engine \
  --write-config

trap - EXIT
restore_service
