from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_telemetry_service_is_bounded_and_precedes_engine() -> None:
    installer = (ROOT / "jetson/tools/install_jetson_kiosk_services.sh").read_text(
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
    assert "pipeline/run.py --config .codex/jetson_production_config.json" in installer
    assert "desktop/kiosk.py" in installer
    assert "desktop/operator.py" in installer
    assert "tools/run_production_engine.py" not in installer
    assert "tools/run_kiosk_display.py" not in installer
    assert "tools/run_operator.py" not in installer
    assert "--engine-only" in installer
    assert 'if [[ "$restart_clients" -eq 1 ]]' in installer


def test_health_probe_requires_current_running_telemetry() -> None:
    probe = (ROOT / "jetson/tools/probe_stack.sh").read_text(encoding="utf-8")

    assert 'get("availability") != "fresh"' in probe
    assert 'get("state") != "running"' in probe
    assert "age_seconds > 30.0" in probe


def test_windows_sync_writes_a_lf_only_tar_file_list() -> None:
    sync_script = (ROOT / "jetson/tools/jetson_sync.ps1").read_text(encoding="utf-8")

    assert "[System.IO.File]::WriteAllText($fileList" in sync_script
    assert '-join "`n") + "`n"' in sync_script
    assert 'Invoke-JetsonNative "tar" @("-czf", $archive, "-T", $fileList)' in sync_script
    assert "--force-local" not in sync_script
    assert "Set-Content -LiteralPath $fileList" not in sync_script
    assert '        "web/.vercel/",' in sync_script


def test_windows_sync_never_copies_or_deletes_environment_files() -> None:
    sync_script = (ROOT / "jetson/tools/jetson_sync.ps1").read_text(encoding="utf-8")

    assert "if ($path -match '(^|/)\\.env($|\\.)') { return $true }" in sync_script
    assert '        ".env*",' in sync_script
    assert '$deleteProtect += "/pipeline/models/"' in sync_script
    assert '$deleteProtect += "/models/"' not in sync_script


def test_deploy_migrates_models_before_sync_and_refreshes_service_launchers() -> None:
    deploy = (ROOT / "jetson/tools/jetson.ps1").read_text(encoding="utf-8")

    migration = deploy.index("Migrating any legacy device-local model drawer")
    sync = deploy.index("Syncing the safe default code payload")
    service_refresh = deploy.index("Refreshing systemd service launchers")
    hardware = deploy.index("Verifying acceleration and attached cameras")
    assert migration < sync < service_refresh < hardware
    assert "models/person/*.pt pipeline/models/person/" in deploy
    assert "models/face/*.pt pipeline/models/face/" in deploy
    assert "models/. pipeline/models/" not in deploy
    assert "install_jetson_kiosk_services.sh --engine-only" in deploy
    assert "pipeline/models/person/yolo26n-pose.pt" in deploy
    assert "pipeline/models/face/adaface_ir101_webface12m.pt" in deploy
    assert "pipeline/src" in deploy
    assert "/src'" in deploy  # one-deploy fallback for the pre-migration checkout
