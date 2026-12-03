import pytest

from pipeline.passage.benchmark import fresh_clock_extension as extension


def test_backup_selection_includes_all_five_days_without_observation_filter():
    slots = extension.clock_minutes()
    assert len(slots) == 1800
    assert slots[0] == "2026-11-16T08:00:00+07:00"
    assert slots[-1] == "2026-11-20T16:59:00+07:00"
    assert len(set(slots)) == len(slots)


def test_backup_cohort_is_source_bound_without_model_outputs():
    receipt = extension.build()
    assert receipt["clock_minute_cell_count"] == 1800
    assert receipt["date"] < receipt["preselected_provisional_school_days"][0]
    assert receipt["original_cohort_receipt_sha256"]
    assert receipt["collection_contract"]["never_treat_unreviewed_or_missing_time_as_no_crossing"]
    assert not receipt["real_precision_recall_claim_allowed"]
    assert receipt["production_action"] == "none_keep_P065"


def test_freeze_does_not_overwrite_existing_receipt(tmp_path, monkeypatch):
    path = tmp_path / "backup.json"
    path.write_text("already frozen")
    monkeypatch.setattr(extension, "RECEIPT", path)
    with pytest.raises(FileExistsError, match="already frozen"):
        extension.freeze()


def test_backup_accepts_primary_receipt_checkout_line_endings_only(tmp_path, monkeypatch):
    lf = extension.original.RECEIPT.read_bytes().replace(b"\r\n", b"\n")
    primary = tmp_path / "primary.json"
    monkeypatch.setattr(extension.original, "RECEIPT", primary)
    for raw in (lf, lf.replace(b"\n", b"\r\n")):
        primary.write_bytes(raw)
        assert extension.verify()["status"] == "predata_backup_selection_integrity_pass"

    primary.write_bytes(lf + b" ")
    with pytest.raises(ValueError, match="no longer matches calendar or source"):
        extension.verify()
