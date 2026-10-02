from __future__ import annotations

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
    assert "SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=30" in installer
    assert "SMARTCAMPUS_RECORDING_PRE_ROLL_CHUNKS=2" in installer
    assert "SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS=60" in installer
    assert "SMARTCAMPUS_RECORDING_RETENTION_CHECK_SECONDS=1800" in installer


def test_remote_ui_bridge_replaced_vnc_entirely() -> None:
    installer = (ROOT / "jetson/deploy/install_services.sh").read_text(
        encoding="utf-8"
    )

    assert "smartcampus-remote.service" in installer
    assert "smartcampus.runtime.remote_server" in installer
    assert "SMARTCAMPUS_REMOTE_HOST=tailscale" in installer
    assert "SMARTCAMPUS_REMOTE_PREVIEW_FPS=15" in installer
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


def test_full_deploy_records_exact_payload_and_selective_sync_invalidates_receipt() -> None:
    sync_script = (ROOT / "jetson/deploy/jetson_sync.ps1").read_text(encoding="utf-8")
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert '[switch]$RecordDeploymentManifest' in sync_script
    assert "workspace_dirty = [bool]($trackedChanges.Count -gt 0)" in sync_script
    assert 'kind = "smartcampus_jetson_source_payload"' in sync_script
    assert "Get-FileHash -Algorithm SHA256" in sync_script
    assert "output/deploy/source_manifest.json" in sync_script
    assert "rm -f '$RemotePath/output/deploy/source_manifest.json'" in sync_script
    assert '@("-RecordDeploymentManifest") + $ForwardArgs' in front_door
    assert "check_deployment_alignment.py --summary" in front_door
    assert "--expected-commit $localCommit" not in front_door
    assert "$phaseCount = 8" in front_door


def test_front_door_alignment_checks_exact_deployed_payload() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert '"alignment"' in front_door
    assert "function Invoke-DeploymentAlignment" in front_door
    assert "rev-parse origin/main" not in front_door
    assert 'Invoke-CurrentRemotePython "jetson/services/check_deployment_alignment.py"' in front_door


def test_engine_deploy_accepts_current_main_working_tree() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    engine_block = front_door.split('    "engine-deploy" {', 1)[1].split(
        '    "recorder-deploy" {', 1
    )[0]
    assert "Assert-CleanWorkingTree" not in engine_block
    assert "IncludeUntracked = $true" in engine_block


def test_passage_benchmark_is_off_path_and_does_not_require_alignment() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")
    helper = (ROOT / "jetson/deploy/passage_benchmark.ps1").read_text(
        encoding="utf-8"
    )

    assert '"passage-benchmark"' in front_door
    block = front_door.split('    "passage-benchmark" {', 1)[1].split(
        '    "engine-deploy" {', 1
    )[0]
    assert "Invoke-DeploymentAlignment" not in block
    assert 'Invoke-Helper "passage_benchmark.ps1"' in block
    assert '"/tmp/smartcampus-passage-current-' in helper
    assert '            config.json `' in helper
    assert '            dev.ps1' in helper
    assert '$EvaluationArgs.Count -eq 1' in helper
    assert '@("help", "--help", "-h")' in helper
    assert "systemctl" not in helper
    assert "jetson_sync.ps1" not in helper
    assert "Evidence class:         benchmark only, not qualification" in helper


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
    assert '"continuity-replay"' in front_door
    assert "Replay retained clips through current continuity logic" in front_door
    assert '"soak"' in front_door
    assert '"profile"' in front_door
    assert '"verify-restarts"' in front_door
    assert "diagnose_resources.sh" in front_door
    assert "pipeline/validation/build_continuity_rescue_replay_manifest.py" in front_door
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


def test_engine_deploy_is_narrow_and_validates_passage_artifacts() -> None:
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
    assert '"pipeline/src/smartcampus/runtime/scheduler.py"' in engine_block
    assert '"pipeline/src/smartcampus/runtime/passage_publish.py"' in engine_block
    assert '"pipeline/src/smartcampus/passage/track_sequence.py"' in engine_block
    assert '"pipeline/src/smartcampus/passage/pilot_runtime.py"' in engine_block
    assert '"pipeline/src/smartcampus/passage/scene_boundary.py"' in engine_block
    assert '"pipeline/src/smartcampus/passage/scene_cardinality.py"' in engine_block
    assert '"pipeline/src/smartcampus/passage/passage_current.pt"' in engine_block
    assert '"pipeline/src/smartcampus/passage/retirement_scene_boundary_lifecycle_v1_seed20261120.pt"' in engine_block
    assert '"pipeline/src/smartcampus/passage/retirement_scene_cardinality_partial_v1_seed20261120.pt"' in engine_block
    assert "person/rtmpose_topdown.py" not in engine_block
    assert "Get-FileHash" in engine_block
    assert "sha256sum -c -" in engine_block
    assert "Refusing engine deploy while a validation audit is active" in engine_block
    assert "systemctl --user restart smartcampus-engine.service" in engine_block
    assert "systemctl --user restart smartcampus-recorder.service" not in engine_block
    assert "Live engine Passage mode does not match tracked config" in engine_block
    assert "Live Passage model hash does not match configured model" in engine_block
    assert "Live Passage scene-boundary hash does not match configured model" in engine_block
    assert "Live Passage scene-cardinality hash does not match configured model" in engine_block
    assert "Live Passage short-start hash does not match configured model" in engine_block
    assert "recorder_pid_before" in engine_block
    assert "recorder_restarts_before" in engine_block
    assert "Persisted validation-audit schedule changed across engine restart" in engine_block


def test_remote_diagnostics_stream_current_local_driver_without_syncing_checkout() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert "function Invoke-CurrentRemotePython" in front_door
    assert 'namespace = {"__name__": "__main__", "__file__": script' in front_door
    assert "__SMARTCAMPUS_CURRENT_PYTHON__" in front_door
    assert 'Invoke-CurrentRemotePython "jetson/services/soak.py"' in front_door
    assert 'Invoke-CurrentRemotePython "pipeline/validation/run_workload_profile.py"' in front_door
    assert 'Invoke-CurrentRemotePython "pipeline/validation/measure_pipeline_capacity.py"' in front_door
    assert 'Invoke-CurrentRemotePython "jetson/services/check_readiness.py"' in front_door
    assert "Invoke-RemotePython" not in front_door


def test_passage_review_planner_streams_current_benchmark_without_syncing_checkout() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert "function Invoke-CurrentPassageReviewPlanner" in front_door
    assert '"/tmp/smartcampus-passage-review-benchmark-' in front_door
    assert '"/tmp/smartcampus-passage-review-result-' in front_door
    assert '$Arguments + @("--benchmark-manifest", $remoteTemp)' in front_door
    assert 'Invoke-CurrentPassageReviewPlanner `' in front_door
    assert "[switch]$CaptureOutput" in front_door
    assert 'Command = "rm -f $(Quote-BashArgument $remoteTemp)' in front_door
    assert "Remove-Item -LiteralPath $localResult -Force" in front_door


def test_passage_video_transport_is_temporary_and_separate_from_review_truth() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert '"passage-video"' in front_door
    assert "function Sync-JetsonVideoReviewPackage" in front_door
    assert 'Invoke-CurrentRemotePython "pipeline/validation/video_review_harness.py"' in front_door
    assert '"output/passage/video_transports/$sessionId-' in front_door
    assert 'Command = "rm -rf $(Quote-BashArgument $remoteTransport)"' in front_door
    assert '"output\\passage\\video_reviews"' in front_door
    assert "Video review package: output/passage/video_reviews/$SessionId/review.mp4" in front_door
    assert "function Invoke-LocalPassageVideoCache" in front_door
    assert '"--max-age-hours", "48"' in front_door
    assert '"--max-total-gb", "4"' in front_door
    assert '"retire"' in front_door
    assert '"--session", $sessionId' in front_door


def test_passage_review_next_chooses_transport_automatically() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert "function Sync-JetsonReviewSource" in front_door
    assert '"camera_a.mp4"' in front_door
    assert '"camera_b.mp4"' in front_door
    assert "$rawLocalThresholdBytes = 48MB" in front_door
    assert "$sourceBytes -le $rawLocalThresholdBytes" in front_door
    assert "$localSource = Sync-JetsonReviewSource -SessionId $sessionId" in front_door
    assert '"prepare",' in front_door
    assert '"--session", $localSource' in front_door
    assert "passage-video prepare --session $sessionId --selection-integrity $selection" in front_door
    assert 'session_dir = "output/passage/video_reviews/$sessionId"' in front_door
    assert "duration_seconds = $package.video.duration_seconds" in front_door
    assert "frame_count = $package.video.frame_count" in front_door


def test_passage_review_pull_is_a_simple_background_buffer_over_next() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert 'if ($reviewAction -eq "pull")' in front_door
    assert "function Assert-JetsonReviewClockHealthy" in front_door
    assert "NTPSynchronized" in front_door
    assert "Asia/Phnom_Penh" in front_door
    assert "Assert-JetsonReviewClockHealthy" in front_door
    assert 'passage-review next --date $dateValue' in front_door
    assert '$count = 6' in front_door
    assert '$count -gt 24' in front_door
    assert 'ready_root = "output/passage/video_reviews"' in front_door
    assert '"--claim-ttl-seconds", "7200"' in front_door


def test_passage_review_status_is_read_only_coverage_alias() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    assert 'if ($reviewAction -eq "status")' in front_door
    assert '$reviewAction = "day"' in front_door
    assert '[void]$reviewArgs.Add("--peek")' in front_door
    assert '[void]$reviewArgs.Add("candidate_blind_navigation")' in front_door


def test_passage_review_save_wires_labels_before_finishing_and_cleanup() -> None:
    front_door = (ROOT / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8")

    save_start = front_door.index('if ($reviewAction -eq "save")')
    save_end = front_door.index('if ($reviewAction -eq "audit")', save_start)
    save = front_door[save_start:save_end]
    assert '"apply-review"' in save
    assert '"promote-passage"' in save
    assert "Get-PassageBenchmarkSource -SessionId $sessionId" in save
    assert '"wire-benchmark"' in save
    assert '"finish-review"' in save
    assert '"retire"' in save
    assert '"--decisions-json"' in save
    assert '[Console]::In.ReadToEnd()' in save
    assert save.index('"wire-benchmark"') < save.index('"finish-review"') < save.index('"retire"')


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
    assert "--imgsz 800" not in prepare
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
