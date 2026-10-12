#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
manifest="$script_dir/perfetto_cuda_producer.json"

readarray -t fields < <(python3 - "$manifest" <<'PY'
import json
import sys

data = json.load(open(sys.argv[1], encoding="utf-8-sig"))
print(data["source"])
print(data["source_commit"])
print(data["patch"])
print(data["patch_sha256"])
print(data["qualified_binary_sha256"])
print(data["install_path"])
PY
)

source_url="${fields[0]}"
source_commit="${fields[1]}"
patch="$repo_root/${fields[2]}"
patch_sha="${fields[3]}"
qualified_sha="${fields[4]}"
install_path="${fields[5]/#\~/$HOME}"

actual_patch_sha="$(sha256sum "$patch" | awk '{print $1}')"
if [[ "$actual_patch_sha" != "$patch_sha" ]]; then
  echo "Perfetto CUDA patch hash mismatch; requalify before installing." >&2
  exit 2
fi

if [[ -f "$install_path" ]]; then
  installed_sha="$(sha256sum "$install_path" | awk '{print $1}')"
  if [[ "$installed_sha" == "$qualified_sha" ]]; then
    echo "Qualified Perfetto CUDA producer already installed: $install_path"
    echo "sha256=$installed_sha"
    exit 0
  fi
fi

for tool in git cargo rustc g++ python3 sha256sum; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Missing build tool: $tool" >&2
    echo "Install a Rust toolchain for this one-time producer build, then rerun." >&2
    exit 2
  fi
done

build_root=/tmp/smartcampus-perfetto-cuda-build
if ! mkdir "$build_root"; then
  echo "Build directory already exists; finish or remove that earlier trial first: $build_root" >&2
  exit 2
fi
trap 'rm -rf -- "$build_root"' EXIT
git clone --quiet "$source_url" "$build_root"
git -C "$build_root" checkout --quiet "$source_commit"
git -C "$build_root" apply --check "$patch"
git -C "$build_root" apply "$patch"
git -C "$build_root" diff --check

export LIBRARY_PATH="/usr/local/cuda/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
(
  cd "$build_root"
  cargo build --release -p perfetto-cuda-injection -j1
)

artifact="$build_root/target/release/libperfetto_cuda_injection.so"
built_sha="$(sha256sum "$artifact" | awk '{print $1}')"
if [[ "$built_sha" != "$qualified_sha" ]]; then
  echo "Rebuilt producer does not match the qualified binary." >&2
  echo "expected=$qualified_sha" >&2
  echo "actual=$built_sha" >&2
  echo "Do not install it until the new bytes are qualified and the manifest is updated." >&2
  exit 3
fi

install -D -m 0755 "$artifact" "$install_path"
echo "Installed qualified Perfetto CUDA producer: $install_path"
echo "sha256=$built_sha"
