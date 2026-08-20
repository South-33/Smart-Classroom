#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
service=smartcampus-engine.service
rtmpose_model="pipeline/src/smartcampus/person/models/rtmpose-t-body7-256x192.onnx"
rtmpose_sha256="a6c2f6a3896a4d51131d14d7a80a3d08b50f559af5a58a45d5b098aef510a70f"
rtmpose_archive_url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip"
scrfd_batch_model="pipeline/src/smartcampus/face/models/scrfd_10g_320_batch.onnx"
scrfd_batch_sha256="875763ba0b0725de5097f2bf2900fb3690667f53ab0f642a0ad31f94581483f8"
# Pin the exact upstream repository revision as well as the file SHA so model
# preparation is reproducible even if the upstream main branch changes.
scrfd_batch_url="https://huggingface.co/alonsorobots/scrfd_320_batched/resolve/65e6cb448b565430440ba2365ca82e94cc89d418/scrfd_10g_320_batch.onnx"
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

ensure_scrfd_batch_model() {
  if [[ -f "$scrfd_batch_model" ]]; then
    echo "$scrfd_batch_sha256  $scrfd_batch_model" | sha256sum --check --status || {
      echo "Existing batched SCRFD artifact failed SHA-256 verification: $scrfd_batch_model" >&2
      exit 36
    }
    return
  fi

  local temp_file
  mkdir -p "$(dirname "$scrfd_batch_model")"
  temp_file="$(mktemp "$(dirname "$scrfd_batch_model")/.scrfd-batch.XXXXXX")"
  echo "Downloading verified dynamic-batch SCRFD-10G production artifact"
  curl --fail --location --silent --show-error "$scrfd_batch_url" --output "$temp_file"
  echo "$scrfd_batch_sha256  $temp_file" | sha256sum --check --status || {
    rm -f "$temp_file"
    echo "Downloaded batched SCRFD artifact failed SHA-256 verification" >&2
    exit 37
  }
  install -m 0644 "$temp_file" "$scrfd_batch_model"
  rm -f "$temp_file"
}

ensure_rtmpose_model
ensure_scrfd_batch_model
.venv/bin/python jetson/deploy/prepare_adaface_engine.py
.venv/bin/python jetson/deploy/prepare_yolo_engine.py \
  --task detect \
  --output yolo26n.engine

trap - EXIT
restore_service
