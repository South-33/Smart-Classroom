from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect time-series telemetry for SmartCampus soak test.")
    parser.add_argument("--ssh", type=str, default="jetsonnum@100.80.147.100")
    parser.add_argument("--ssh-key", type=str, default=r"C:\Users\Venom\.ssh\jetson_orin_nano_codex_ed25519")
    parser.add_argument("--output", type=Path, default=Path("output/soak_telemetry.md"))
    return parser.parse_args()


def run_ssh(cmd_str: str, ssh_target: str, ssh_key: str) -> str:
    if ssh_target.lower() == "local":
        res = subprocess.run(cmd_str, shell=True, capture_output=True, text=True)
        return res.stdout
    ssh_cmd = ["ssh", "-i", ssh_key, ssh_target, cmd_str]
    res = subprocess.run(ssh_cmd, capture_output=True, text=True)
    return res.stdout


def fetch_telemetry_snapshot(ssh_target: str, ssh_key: str) -> dict[str, str | float | int]:
    remote_script = """python3 -c '
import json, os, sys
from pathlib import Path
import smartcampus.system_resources as sr

res = sr.system_memory_snapshot()
thermal = sr.jetson_thermal_snapshot()

# Process RSS
main_pid = None
cam_a_rss = 0
cam_b_rss = 0
for p in Path("/proc").glob("[0-9]*"):
    try:
        cmd = (p / "cmdline").read_bytes().decode("utf-8", errors="ignore")
        if "run_pipeline.py" in cmd:
            main_pid = int(p.name)
        elif "camera-reader-0" in cmd or "camera_index=0" in cmd:
            st = (p / "status").read_text()
            for line in st.splitlines():
                if line.startswith("VmRSS:"):
                    cam_a_rss = int(line.split()[1]) // 1024
        elif "camera-reader-2" in cmd or "camera_index=2" in cmd:
            st = (p / "status").read_text()
            for line in st.splitlines():
                if line.startswith("VmRSS:"):
                    cam_b_rss = int(line.split()[1]) // 1024
    except Exception:
        pass

res["main_pid"] = main_pid
res["cam_a_rss_mb"] = cam_a_rss
res["cam_b_rss_mb"] = cam_b_rss
res["cpu_temp_c"] = thermal.get("cpu_temp_c")
res["gpu_temp_c"] = thermal.get("gpu_temp_c")

print(json.dumps(res))
'"""
    raw_json = run_ssh(remote_script, ssh_target, ssh_key)
    try:
        return json.loads(raw_json.strip())
    except Exception:
        return {}


def fetch_log_metrics(ssh_target: str, ssh_key: str) -> dict[str, float | str]:
    log_cmd = "sudo journalctl -u user@1000.service -n 40 --no-pager"
    logs = run_ssh(log_cmd, ssh_target, ssh_key)
    
    fps = 0.0
    detect_ms = 0.0
    latency_ms = 0.0
    for line in logs.splitlines():
        if "combined AI" in line:
            m = re.search(r"combined AI ([\d\.]+) FPS", line)
            if m:
                fps = float(m.group(1))
        if "detect_ms=" in line:
            m = re.search(r"detect_ms=([\d\.]+)", line)
            if m:
                detect_ms = float(m.group(1))
        if "latency_ms=" in line:
            m = re.search(r"latency_ms=([\d\.]+)", line)
            if m:
                latency_ms = float(m.group(1))

    return {
        "combined_fps": round(fps, 2),
        "detect_ms": round(detect_ms, 2),
        "latency_ms": round(latency_ms, 2),
    }


def main() -> None:
    args = parse_args()
    snap = fetch_telemetry_snapshot(args.ssh, args.ssh_key)
    metrics = fetch_log_metrics(args.ssh, args.ssh_key)
    
    rss_mb = round((snap.get("process_rss_bytes") or 0) / (1024 * 1024), 1)
    rss_anon_mb = round((snap.get("process_rss_anon_bytes") or 0) / (1024 * 1024), 1)
    rss_shmem_mb = round((snap.get("process_rss_shmem_bytes") or 0) / (1024 * 1024), 1)
    vm_swap_mb = round((snap.get("process_vm_swap_bytes") or 0) / (1024 * 1024), 1)
    avail_mb = round((snap.get("memory_available_bytes") or 0) / (1024 * 1024), 1)
    swap_used_mb = round((snap.get("swap_used_bytes") or 0) / (1024 * 1024), 1)
    cuda_alloc_mb = round((snap.get("pytorch_cuda_allocated_bytes") or 0) / (1024 * 1024), 1)
    cuda_res_mb = round((snap.get("pytorch_cuda_reserved_bytes") or 0) / (1024 * 1024), 1)

    print("=======================================================================")
    print("           SMARTCAMPUS JETSON SOAK TELEMETRY SNAPSHOT                   ")
    print("=======================================================================")
    print(f"Timestamp           : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Main Process RSS    : {rss_mb} MiB (Anon: {rss_anon_mb} MiB, Shmem: {rss_shmem_mb} MiB)")
    print(f"Main VmSwap         : {vm_swap_mb} MiB")
    print(f"Camera A Worker RSS : {snap.get('cam_a_rss_mb', 0)} MiB")
    print(f"Camera B Worker RSS : {snap.get('cam_b_rss_mb', 0)} MiB")
    print(f"PyTorch CUDA Alloc  : {cuda_alloc_mb} MiB (Reserved: {cuda_res_mb} MiB)")
    print(f"System MemAvailable : {avail_mb} MiB")
    print(f"System Swap Used    : {swap_used_mb} MiB")
    print(f"Detect Latency      : {metrics['detect_ms']} ms")
    print(f"Combined AI FPS     : {metrics['combined_fps']} FPS")
    print("=======================================================================")


if __name__ == "__main__":
    main()
