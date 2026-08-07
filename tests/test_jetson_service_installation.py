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


def test_health_probe_requires_current_running_telemetry() -> None:
    probe = (ROOT / "jetson/tools/probe_stack.sh").read_text(encoding="utf-8")

    assert 'get("availability") != "fresh"' in probe
    assert 'get("state") != "running"' in probe
    assert "age_seconds > 30.0" in probe


def test_windows_sync_writes_a_lf_only_tar_file_list() -> None:
    sync_script = (ROOT / "jetson/tools/jetson_sync.ps1").read_text(encoding="utf-8")

    assert "[System.IO.File]::WriteAllText($fileList" in sync_script
    assert '-join "`n") + "`n"' in sync_script
    assert '"--force-local", "-czf"' in sync_script
    assert "Set-Content -LiteralPath $fileList" not in sync_script


def test_windows_sync_never_copies_or_deletes_environment_files() -> None:
    sync_script = (ROOT / "jetson/tools/jetson_sync.ps1").read_text(encoding="utf-8")

    assert "if ($path -match '(^|/)\\.env($|\\.)') { return $true }" in sync_script
    assert '        ".env*",' in sync_script
