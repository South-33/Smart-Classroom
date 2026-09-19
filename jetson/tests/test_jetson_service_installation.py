from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_telemetry_service_is_bounded_and_precedes_engine() -> None:
    installer = (ROOT / "jetson/deploy/install_services.sh").read_text(
        encoding="utf-8"
    )

    assert "smartcampus-telemetry.service" in installer
    assert "Before=smartcampus-engine.service" in installer
    assert "Wants=network-online.target smartcampus-telemetry.service" in installer
    assert "MemoryMax=96M" in installer
    assert "CPUWeight=1" in installer
    assert "IOWeight=1" in installer
    assert "UMask=0077" in installer
    assert "export PYTHONPATH=" in installer
    assert "-m smartcampus.runtime.run --config config.json" in installer
    assert "-m ui.terminal.app" in installer
    assert "-m ui.desktop.app" not in installer
    assert "tools/run_production_engine.py" not in installer
    assert "tools/run_terminal_display.py" not in installer
    assert "tools/run_desktop.py" not in installer
    assert "Environment=SMARTCAMPUS_JETSON_PERFORMANCE=1" in installer
    assert "SMARTCAMPUS_JETSON_PERFORMANCE_HOLD" not in installer
    assert "--engine-only" in installer
    assert "--defer-restarts" in installer
    assert "Environment=SMARTCAMPUS_JETSON_GPU_PROFILE=turbo" in installer
    assert "Environment=SMARTCAMPUS_JETSON_CPU_MAX_KHZ=1497600" in installer
    assert 'if [[ "$restart_services" -eq 1 ]]' in installer
    assert 'if [[ "$restart_clients" -eq 1 ]]' in installer


def test_installer_uses_only_current_terminal_service_names() -> None:
    installer = (ROOT / "jetson/deploy/install_services.sh").read_text(encoding="utf-8")

    assert "SMARTCAMPUS_TERMINAL_" in installer
    assert "smartcampus-terminal.service" in installer
    assert "SMARTCAMPUS_KIOSK_" not in installer
    assert "smartcampus-kiosk.service" not in installer
    assert "smartcampus-operator-display.service" not in installer
    assert "smartcampus-operator.service" not in installer


def test_vnc_desktop_units_are_fully_retired() -> None:
    installer = (ROOT / "jetson/deploy/install_services.sh").read_text(
        encoding="utf-8"
    )

    assert "Xvfb" not in installer
    assert "x11vnc" not in installer
    assert "xfwm4" not in installer
    assert 'cat >"$unit_dir/smartcampus-desktop-display.service"' not in installer
    assert 'cat >"$unit_dir/smartcampus-desktop-ui.service"' not in installer
    assert "smartcampus-desktop.service" not in installer
    assert "smartcampus-desktop-ui.service" not in installer
    assert "smartcampus-desktop-display.service" not in installer
    assert "jetson-screen-vnc.service" not in installer
    assert "jetson-screen-novnc.service" not in installer
    assert "jetson-clipboard.service" not in installer


def test_dedicated_terminal_session_avoids_unused_desktop_background_work() -> None:
    installer = (ROOT / "jetson/deploy/install_services.sh").read_text(
        encoding="utf-8"
    )
    terminal_session = (ROOT / "jetson/deploy/configure_terminal_session.sh").read_text(
        encoding="utf-8"
    )

    assert "configure_terminal_session.sh" in installer
    assert "gnome-software-service.desktop" in terminal_session
    assert "update-notifier.desktop" in terminal_session
    assert "ubuntu-advantage-notification.desktop" in terminal_session
    assert "ubuntu-report-on-upgrade.desktop" in terminal_session
    assert "snap-userd-autostart.desktop" in terminal_session
    assert "nvpmodel_indicator.desktop" in terminal_session
    assert "tracker-miner-fs-3.desktop" in terminal_session
    assert "org.gnome.Evolution-alarm-notify.desktop" in terminal_session
    assert "systemctl --user mask --now" in terminal_session
    assert "tracker-miner-fs-3.service" in terminal_session
    assert "org.gnome.SettingsDaemon.PrintNotifications.service" in terminal_session
    assert "org.gnome.Software.service" in terminal_session
    assert "org.freedesktop.PackageKit.service" in terminal_session
    assert "Exec=/bin/false" in terminal_session
    assert "pkill -x update-notifier" in terminal_session
    assert "pkill -f '^/usr/bin/python3 /usr/bin/update-manager( |$)'" in terminal_session
    assert "xfce4-panel" not in installer
    assert "xfdesktop" not in installer
    assert "QT_QPA_PLATFORM=xcb" in installer
    assert "docker.service docker.socket containerd.service" in installer
    assert "bluetooth.service ModemManager.service" in installer
    assert "avahi-daemon.service avahi-daemon.socket" in installer
    assert "power-profiles-daemon.service" in installer
    assert "mask --now packagekit.service fwupd.service" in installer
    assert "NetworkManager" in installer
    assert "tailscaled" in installer
    assert "no-show-notifications true" in terminal_session
    assert "download-updates-notify false" in terminal_session
    assert "org.gnome.desktop.notifications show-banners false" in terminal_session


def test_terminal_app_runs_fullscreen_capable() -> None:
    terminal_app = (ROOT / "ui/terminal/app.py").read_text(
        encoding="utf-8"
    )
    assert "showFullScreen" in terminal_app
    assert "Qt.WindowStaysOnTopHint" in terminal_app
    assert "Qt.FramelessWindowHint" in terminal_app



def test_automatic_recorder_is_low_priority_and_resource_bounded() -> None:
    installer = (ROOT / "jetson/deploy/install_services.sh").read_text(
        encoding="utf-8"
    )

    assert "smartcampus-recorder.service" in installer
    assert "smartcampus.runtime.automatic_recording" in installer
    assert "source \"\\$settings\"" in installer
    assert "set -a" in installer
    assert "CPUQuota=50%" in installer
    assert "CPUWeight=1" in installer
    assert "IOWeight=1" in installer
    assert "CPUSchedulingPolicy=idle" in installer
    assert "IOSchedulingClass=idle" in installer
    assert "Nice=19" in installer
    assert "OOMScoreAdjust=900" in installer
    assert "MemoryHigh=256M" in installer
    assert "MemoryMax=320M" in installer
    assert "MemorySwapMax=0" in installer
    assert "TasksMax=32" in installer
    assert "SMARTCAMPUS_RECORDING_EVENT_FPS=15" in installer
    assert "SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS=60" in installer
    assert "SMARTCAMPUS_RECORDING_RETENTION_CHECK_SECONDS=1800" in installer


def test_remote_ui_bridge_replaced_vnc_entirely() -> None:
    installer = (ROOT / "jetson/deploy/install_services.sh").read_text(
        encoding="utf-8"
    )

    assert "smartcampus-remote.service" in installer
    assert "smartcampus.runtime.remote_server" in installer
    assert "SMARTCAMPUS_REMOTE_HOST=tailscale" in installer
    assert "SMARTCAMPUS_REMOTE_PREVIEW_FPS=30" in installer
    assert "SMARTCAMPUS_TERMINAL_REFRESH_FPS=30" in installer
    assert "MemoryMax=256M" in installer
    assert "CPUQuota=100%" in installer
    enable_block = installer.split("systemctl --user enable \\\n", 1)[1].split(
        "systemctl --user restart smartcampus-telemetry.service", 1
    )[0]
    assert "smartcampus-remote.service" in enable_block
    assert "smartcampus-desktop-display.service" not in enable_block
    assert "smartcampus-desktop-ui.service" not in enable_block
    vnc_launcher = ROOT / "jetson/remote/vnc.ps1"
    assert not vnc_launcher.exists()


def test_health_probe_requires_current_running_telemetry() -> None:
    probe = (ROOT / "jetson/services/probe_stack.sh").read_text(encoding="utf-8")
    checker = (ROOT / "jetson/services/check_production_runtime.py").read_text(
        encoding="utf-8"
    )

    assert 'get("availability") != "fresh"' in probe
    assert 'get("state") != "running"' in probe
    assert "age_seconds > 30.0" in probe
    assert "check_production_runtime.py" in probe
    assert "AdaFace runtime" in checker
    assert "top-down pose runtime" in checker
    assert "YOLO runtime" in checker
    assert "tensorrt-fp16/" in checker
    assert "board power" in checker
    assert "temperature" in checker
    assert "smartcampus-recorder.service" in probe
    assert "production_not_ready" in probe
    assert "recording_source_error" in checker
    assert "source_age_seconds" in checker


def test_windows_sync_writes_a_lf_only_tar_file_list() -> None:
    sync_script = (ROOT / "jetson/deploy/jetson_sync.ps1").read_text(encoding="utf-8")

    assert "[System.IO.File]::WriteAllText($fileList" in sync_script
    assert '-join "`n") + "`n"' in sync_script
    assert 'Invoke-JetsonNative "tar" @("-czf", $archive, "-T", $fileList)' in sync_script
    assert "--force-local" not in sync_script
    assert "Set-Content -LiteralPath $fileList" not in sync_script
    assert '        "web/",' in sync_script


def test_remote_commands_stream_over_one_ssh_session() -> None:
    environment = (ROOT / "jetson/deploy/jetson_env.ps1").read_text(encoding="utf-8")
    executor = (ROOT / "jetson/deploy/jetson_exec.ps1").read_text(encoding="utf-8")

    assert "function Invoke-JetsonSshScript" in environment
    assert "RedirectStandardInput = $true" in environment
    assert "UTF8Encoding]::new($false)" in environment
    assert "Invoke-JetsonSshScript" in executor
    assert "$global:LASTEXITCODE = 0" in executor
    assert 'Invoke-JetsonNative "scp"' not in executor
    assert "smartcampus-jetson-exec-" not in executor


def test_windows_selective_sync_is_non_destructive() -> None:
    sync_script = (ROOT / "jetson/deploy/jetson_sync.ps1").read_text(encoding="utf-8")

    assert "function Test-SyncIncluded" in sync_script
    assert '[string[]]$Only = @()' in sync_script
    assert '[switch]$IncludeUntracked' in sync_script
    assert '"-IncludeUntracked is only allowed with an explicit -Only selection."' in sync_script
    assert '$deleteFlag = if ($Only -and $Only.Count -gt 0) { "" } else { "--delete" }' in sync_script
    assert 'Write-Host ("Selective sync    : {0}"' in sync_script
    assert "Skipping Windows device-name entry from sync payload" in sync_script
    assert "function Get-UnmatchedOnlySelections" in sync_script
    assert "Selective sync omitted requested path(s)" in sync_script
    assert "re-run with -IncludeUntracked" in sync_script


def test_jetson_front_door_treats_bare_sync_arguments_as_only_paths() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    sync_block = front_door.split('    "sync" {', 1)[1].split('    "plan" {', 1)[0]
    plan_block = front_door.split('    "plan" {', 1)[1].split('    "readiness" {', 1)[0]
    assert 'Invoke-HelperDirect "jetson_sync.ps1" @{ Only = $ForwardArgs }' in sync_block
    assert 'Only = $ForwardArgs' in plan_block
    assert 'PlanOnly = $true' in plan_block
    assert 'StartsWith("-")' in sync_block
    assert 'StartsWith("-")' in plan_block


def test_windows_sync_defaults_to_tracked_runtime_source() -> None:
    sync_script = (ROOT / "jetson/deploy/jetson_sync.ps1").read_text(encoding="utf-8")

    assert "git -C $repoRoot ls-files" in sync_script
    assert "function Test-SyncSourceAllowed" in sync_script
    assert "(Test-SyncSourceAllowed -RelativePath $relative)" in sync_script
    assert '$IncludeUntracked -and' in sync_script
    assert '(Test-SyncIncluded -RelativePath $path -IsDirectory:$false)' in sync_script
    assert '        "ui/desktop/",' in sync_script
    assert '        "web/",' in sync_script
    assert '        "classroom-automation/private/",' in sync_script
    assert '        "classroom-automation/reference/",' in sync_script
    assert '[switch]$WithTests' in sync_script
    assert '$WithTests = $true' in sync_script
    assert '$path -like "*.ps1"' in sync_script


def test_full_deploy_records_exact_payload_and_selective_sync_invalidates_receipt() -> None:
    sync_script = (ROOT / "jetson/deploy/jetson_sync.ps1").read_text(encoding="utf-8")
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert '[switch]$RecordDeploymentManifest' in sync_script
    assert "Refusing a full production deployment receipt from a dirty tracked working tree" in sync_script
    assert 'kind = "smartcampus_jetson_source_payload"' in sync_script
    assert "Get-FileHash -Algorithm SHA256" in sync_script
    assert "output/deploy/source_manifest.json" in sync_script
    assert "rm -f '$RemotePath/output/deploy/source_manifest.json'" in sync_script
    assert '@("-RecordDeploymentManifest") + $ForwardArgs' in front_door
    assert "check_deployment_alignment.py --expected-commit $localCommit --summary" in front_door
    assert "$phaseCount = 8" in front_door


def test_front_door_has_published_commit_alignment_check() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert '"alignment"' in front_door
    assert "function Invoke-DeploymentAlignment" in front_door
    assert "git -C $repoRoot rev-parse origin/main" in front_door
    assert "is not aligned with origin/main" in front_door
    assert 'Invoke-RemotePython "jetson/services/check_deployment_alignment.py"' in front_door


def test_windows_sync_never_copies_or_deletes_environment_files() -> None:
    sync_script = (ROOT / "jetson/deploy/jetson_sync.ps1").read_text(encoding="utf-8")

    assert "if ($path -match '(^|/)\\.env($|\\.)') { return $true }" in sync_script
    assert '        ".env*",' in sync_script
    assert '$deleteProtect += "/pipeline/src/smartcampus/person/models/"' in sync_script
    assert '$deleteProtect += "/pipeline/src/smartcampus/face/models/"' in sync_script
    assert '        "/*.engine.json",' in sync_script


def test_deploy_uses_only_canonical_layout_and_refreshes_services_before_hardware() -> None:
    deploy = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    sync = deploy.index("Syncing the safe default code payload")
    service_refresh = deploy.index("Refreshing systemd service launchers")
    hardware = deploy.index("Verifying runtime contract, acceleration, and attached cameras")
    assert sync < service_refresh < hardware
    assert "install_services.sh --engine-only --defer-restarts" in deploy
    assert "prepare_models.sh" in deploy
    assert "RemotePath)/pipeline/src" in deploy
    assert '[string[]]$ForwardArgs = @()' in deploy
    assert '[string[]]$Args' not in deploy
    assert "$RestartClients" not in deploy
    assert "$phaseCount = 8" in deploy
    assert "pip uninstall --disable-pip-version-check --quiet --yes smartcampus-doorway" in deploy
    assert "pip install --disable-pip-version-check --quiet --only-binary=:all: convex==0.7.0" in deploy
    assert "pip install --disable-pip-version-check --quiet --no-build-isolation --no-deps --editable ." in deploy
    assert "check_production_runtime.py --wait-seconds 120" in deploy
    assert "check_bringup.py --concise" in deploy
    assert "Holding the GPU-heavy engine stopped across preparation and hardware verification" in deploy
    assert 'systemctl --user start "`$service"' in deploy
    assert "systemctl --user restart smartcampus-recorder.service smartcampus-remote.service smartcampus-terminal.service" in deploy
    final_services = deploy.index("Starting and verifying the final production service set")
    final_runtime = deploy.rindex("check_production_runtime.py --wait-seconds 120 --summary")
    assert final_services < final_runtime
    assert 'Invoke-TimedStep "Remote deployment"' in deploy
    assert "$remoteDeploy" in deploy
    assert "Migrating any legacy device-local model drawer" not in deploy
    assert "model drawer" not in deploy


def test_jetson_front_door_owns_qualification_and_diagnostic_harnesses() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert '"diagnose"' in front_door
    assert '"continuity-harvest"' in front_door
    assert '"continuity-replay"' in front_door
    assert "Diagnostic one-clip archive replay; never promotion evidence" in front_door
    assert '"soak"' in front_door
    assert '"profile"' in front_door
    assert '"verify-restarts"' in front_door
    assert "diagnose_resources.sh" in front_door
    assert "pipeline/validation/run_continuity_rescue_harvest.py" in front_door
    assert "pipeline/validation/build_continuity_rescue_replay_manifest.py" in front_door
    assert '"--current-engine-census"' in front_door
    assert "output/validation/continuity_rescue_frozen" in front_door
    assert "jetson/services/soak.py" in front_door
    assert "pipeline/validation/run_workload_profile.py" in front_door
    assert "verify_restart_isolation.sh" in front_door


def test_recorder_deploy_is_narrow_and_preserves_engine_and_audit_schedule() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")
    recorder_block = front_door.split('    "recorder-deploy" {', 1)[1].split(
        '    "recorder-audit-policy" {', 1
    )[0]

    assert '"recorder-deploy"' in front_door
    assert 'Invoke-HelperDirect "jetson_sync.ps1" @{ Only = $requested }' in recorder_block
    assert "smartcampus-recorder.service" in recorder_block
    assert "systemctl --user restart smartcampus-recorder.service" in recorder_block
    assert "systemctl --user restart smartcampus-engine.service" not in recorder_block
    assert "engine_pid_before" in recorder_block
    assert "engine_restarts_before" in recorder_block
    assert "schedule_sha_before" in recorder_block
    assert "schedule_sha_after" in recorder_block
    assert "Persisted validation-audit schedule changed across recorder restart" in recorder_block


def test_engine_deploy_is_narrow_and_excludes_retired_optional_perception() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")
    engine_block = front_door.split('    "engine-deploy" {', 1)[1].split(
        '    "recorder-deploy" {', 1
    )[0]

    assert '"engine-deploy"' in front_door
    assert "IncludeUntracked = $true" in engine_block
    assert 'Only = $requested' in engine_block
    assert '"config.json"' in engine_block
    assert '"pipeline/src/smartcampus/config.py"' in engine_block
    assert '"pipeline/src/smartcampus/pipeline_contract.py"' in engine_block
    assert '"pipeline/src/smartcampus/types.py"' in engine_block
    assert '"pipeline/src/smartcampus/cameras/adaptive_exposure.py"' in engine_block
    assert '"pipeline/src/smartcampus/person/topdown_pose.py"' in engine_block
    assert '"pipeline/src/smartcampus/runtime/recognition.py"' in engine_block
    assert '"pipeline/src/smartcampus/passage/track_sequence.py"' in engine_block
    assert '"pipeline/src/smartcampus/passage/pilot_runtime.py"' in engine_block
    assert '"pipeline/src/smartcampus/passage/passage_current.pt"' in engine_block
    assert "person/body_reid.py" not in engine_block
    assert "person/personvit_tensorrt.py" not in engine_block
    assert "person/rtmpose_topdown.py" not in engine_block
    assert "Get-FileHash" in engine_block
    assert "sha256sum -c -" in engine_block
    assert "Refusing engine deploy while a validation audit is active" in engine_block
    assert "systemctl --user restart smartcampus-engine.service" in engine_block
    assert "systemctl --user restart smartcampus-recorder.service" not in engine_block
    assert "Tracked production config must keep learned Body ReID disabled" in engine_block
    assert "Live engine unexpectedly reports learned Body ReID enabled" in engine_block
    assert "Enabled Passage must use the successor pilot mode" in engine_block
    assert "Live engine did not report enabled production Passage pilot" in engine_block
    assert "Live Passage model hash does not match configured model" in engine_block
    assert "recorder_pid_before" in engine_block
    assert "recorder_restarts_before" in engine_block
    assert "Persisted validation-audit schedule changed across engine restart" in engine_block


def test_stale_duplicate_jetson_harnesses_are_not_tracked() -> None:
    tracked = {
        Path(path).name
        for path in subprocess.check_output(
            ["git", "ls-files"], cwd=ROOT, text=True
        ).splitlines()
    }
    for name in (
        "analyze_engine_health.sh",
        "probe_stack_details.sh",
        "soak_probe.sh",
        "test_engine_restart.sh",
        "test_restart_isolation.sh",
        "install_calibration_launcher_probe.sh",
        "install_jetson_desktop_service.sh",
        "probe_current_config.sh",
        "probe_vnc.sh",
        "service_exit_probe.sh",
    ):
        assert name not in tracked


def test_model_preparation_has_exclusive_cuda_ownership_and_restores_engine() -> None:
    prepare = (ROOT / "jetson/deploy/prepare_models.sh").read_text(
        encoding="utf-8"
    )

    assert "systemctl --user stop" in prepare
    assert "trap restore_service EXIT" in prepare
    assert "systemctl --user start" in prepare
    assert "prepare_adaface_engine.py" in prepare
    assert "SMARTCAMPUS_PREPARE_ANTI_SPOOF" in prepare
    assert 'if [[ "$prepare_anti_spoof" == 1 ]]' in prepare
    assert "Skipping disabled MiniFAS anti-spoof artifacts" in prepare
    assert "prepare_yolo_engine.py" in prepare
    assert "pipeline/src/smartcampus/person/models/yolo26n.pt" in prepare
    assert "pipeline/src/smartcampus/person/models/yolo26n-pose.pt" in prepare
    assert "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9" in prepare
    assert "sha256sum --check --status" in prepare
    assert "pipeline/src/smartcampus/face/models/adaface_ir101_webface12m.pt" in prepare
    assert "--task detect" in prepare
    assert "--output yolo26n.engine" in prepare
    assert "--task pose" in prepare
    assert "--imgsz 640" in prepare
    assert "--batch 2" in prepare
    assert "--static" not in prepare
    assert "--output yolo26n-pose.engine" in prepare


def test_readiness_check_checks_required_canonical_models() -> None:
    readiness = (ROOT / "jetson/services/check_readiness.py").read_text(encoding="utf-8")

    assert "CANONICAL_ADAFACE_MODEL_SOURCE" in readiness
    assert "CANONICAL_TOPDOWN_POSE_ENGINE" in readiness
    assert "CANONICAL_TOPDOWN_POSE_MODEL_SOURCE" in readiness
    assert 'ROOT_DIR / CANONICAL_ADAFACE_MODEL_SOURCE' in readiness
    assert 'ROOT_DIR / CANONICAL_TOPDOWN_POSE_MODEL_SOURCE' in readiness
    assert 'ROOT_DIR / CANONICAL_TOPDOWN_POSE_ENGINE' in readiness
    assert 'ROOT_DIR / "models" / "face"' not in readiness
    assert '_missing_model_files(report["models"])' in readiness
    assert '"model_failures": model_failures' in readiness
