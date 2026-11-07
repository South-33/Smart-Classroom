"""Fresh-seed confirmation of the subject-level handoff-gap reproduction.

V1 found two predeclared visibility gaps (600 ms and 1200 ms) that created
multiple below-threshold P065 exit misses while matched retreat controls stayed
free of settled exit events.  This experiment does not select a model.  It
repeats only those two already-selected mechanisms on a larger fresh paired
population before any representation work is allowed to use them.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Iterator, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.subject_handoff_gap_reproduction import run as base
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
V1_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/subject-handoff-gap-reproduction-v1-freeze-20261106.json"
V1_RESULT = ROOT / "pipeline/passage/benchmark/receipts/subject-handoff-gap-reproduction-v1-result-20261106.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/subject-handoff-gap-confirmation-v2-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/subject-handoff-gap-confirmation-v2-result-20261106.json"

PROTOCOL = deepcopy(base.PROTOCOL)
PROTOCOL.update({
    "seed": 2026126101,
    "split": "subject-handoff-gap-confirmation-v2",
    "pair_count": 32,
    "total_gap_ms_arms": [600.0, 1200.0],
})


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


@contextmanager
def _confirmation_protocol() -> Iterator[None]:
    original = base.PROTOCOL
    base.PROTOCOL = PROTOCOL
    try:
        yield
    finally:
        base.PROTOCOL = original


def _v1_evidence() -> dict[str, Any]:
    if not V1_FREEZE.is_file() or not V1_RESULT.is_file():
        raise FileNotFoundError("handoff-gap confirmation requires completed V1 evidence")
    result = json.loads(V1_RESULT.read_text(encoding="utf-8"))
    if result.get("decision") != "candidate_reconstruction_arm_found_confirm_fresh_seed_before_model":
        raise RuntimeError("V1 handoff-gap decision changed")
    if result.get("reviewed_real_used") is not False:
        raise RuntimeError("V1 handoff-gap evidence unexpectedly used reviewed real")
    selected = sorted(str(value) for value in result.get("candidate_reproduction_arms", []))
    if selected != ["gap_1200ms", "gap_600ms"]:
        raise RuntimeError(f"V1 selected handoff-gap arms changed: {selected}")
    return result


def _pairing_proof() -> dict[str, Any]:
    with _confirmation_protocol():
        return base._pairing_proof()


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError("handoff-gap confirmation artifacts already exist")
    _v1_evidence()
    _model, metadata, digest = base._source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_subject_handoff_gap_confirmation_v2_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Do the V1-selected 600 ms and 1200 ms subject-level cross-camera visibility gaps "
            "independently reproduce multiple below-threshold frozen-P065 exit misses on a "
            "larger fresh paired population while matched retreat controls stay safe?"
        ),
        "protocol": PROTOCOL,
        "confirmation_rule": (
            "Both preselected arms must keep all positive truths observable, create at least "
            "four settled positive misses, keep every positive miss below every loaded exit-lane "
            "threshold, and produce at most one settled exit across their matched negatives. "
            "No arm, gap, threshold, model, or post-filter is selected from this confirmation."
        ),
        "pairing_proof": _pairing_proof(),
        "v1_evidence": {
            "freeze": str(V1_FREEZE.relative_to(ROOT)).replace("\\", "/"),
            "freeze_sha256": sha256_file(V1_FREEZE),
            "result": str(V1_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "result_sha256": sha256_file(V1_RESULT),
            "selected_arms": ["gap_600ms", "gap_1200ms"],
        },
        "source_p065": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
        },
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "base_helper": {
            "path": str(Path(base.__file__).resolve().relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(Path(base.__file__).resolve()),
        },
        "owner_sources": base._source_hashes(),
        "reviewed_real_used": False,
        "model_selection": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    _v1_evidence()
    if frozen.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("handoff-gap confirmation helper changed after freeze")
    if frozen.get("base_helper", {}).get("sha256") != sha256_file(Path(base.__file__).resolve()):
        raise RuntimeError("handoff-gap base helper changed after confirmation freeze")
    if frozen.get("owner_sources") != base._source_hashes():
        raise RuntimeError("Passage owner sources changed after handoff-gap confirmation freeze")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after handoff-gap confirmation freeze")
    if frozen.get("v1_evidence", {}).get("result_sha256") != sha256_file(V1_RESULT):
        raise RuntimeError("V1 handoff-gap result changed after confirmation freeze")
    return frozen


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists():
        raise RuntimeError("handoff-gap confirmation seed already consumed")
    if not torch.cuda.is_available():
        raise RuntimeError("handoff-gap confirmation requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="subject-handoff-gap-confirmation-v2"):
        with _confirmation_protocol():
            rows = base._build()
        model, metadata, digest = base._source_model()
        if digest != frozen["source_p065"]["sha256"]:
            raise RuntimeError("P065 changed during handoff-gap confirmation")
        model = model.to(device).eval()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        exit_index = live.DIRECTIONS.index("exit")
        exit_thresholds = torch.tensor(
            [row[exit_index] for row in thresholds], dtype=torch.float32
        )

        summaries: dict[str, Any] = {}
        for total_gap_ms in PROTOCOL["total_gap_ms_arms"]:
            arm = f"gap_{int(total_gap_ms)}ms"
            arm_rows = [row for row in rows if row[0] == arm]
            examples = [row[4] for row in arm_rows]
            logits_rows = training._logits_for_examples(model, examples, device=device)
            positives: list[dict[str, Any]] = []
            negatives: list[dict[str, Any]] = []
            for (_arm, pair_index, role, _item, example), logits in zip(
                arm_rows, logits_rows, strict=True
            ):
                probabilities = torch.sigmoid(logits[:, exit_index, :])
                events = training._events_for_logits(
                    example,
                    logits,
                    thresholds=thresholds,
                    peak_prominence=prominence,
                )
                _pairs, _matched_events, matched_truth = _match_events_to_truth(
                    events,
                    example.truth_events,
                    event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
                )
                if role == "positive":
                    exit_truths = [
                        (index, truth)
                        for index, truth in enumerate(example.truth_events)
                        if truth.direction == "exit"
                        and truth.key in example.observable_event_keys
                    ]
                    if len(exit_truths) != 1:
                        positives.append({"observable": False})
                        continue
                    truth_index, truth = exit_truths[0]
                    center = float(truth.timestamp_ms) + float(live.DECISION_DELAY_MS)
                    near = (
                        (example.timestamps_ms - center).abs()
                        <= float(training.DEFAULT_EVENT_ASSOCIATION_MS) + 1e-9
                    )
                    maxima = probabilities[near].amax(dim=0).cpu()
                    margins = maxima - exit_thresholds
                    positives.append({
                        "observable": True,
                        "matched": truth_index in matched_truth,
                        "below_all": bool((margins < 0).all()),
                        "max_threshold_margin": float(margins.max()),
                    })
                else:
                    maxima = probabilities.amax(dim=0).cpu()
                    margins = maxima - exit_thresholds
                    negatives.append({
                        "settled_exit_events": sum(
                            1 for event in events if event.direction == "exit"
                        ),
                        "max_threshold_margin": float(margins.max()),
                    })

            observable = [row for row in positives if row.get("observable")]
            misses = [row for row in observable if not row["matched"]]
            low = [row for row in misses if row["below_all"]]
            negative_events = sum(int(row["settled_exit_events"]) for row in negatives)
            expected = int(PROTOCOL["pair_count"])
            passed = (
                len(observable) == expected
                and len(misses) >= 4
                and len(low) == len(misses)
                and negative_events <= 1
            )
            summaries[arm] = {
                "positive_worlds": len(positives),
                "positive_observable_truths": len(observable),
                "positive_settled_misses": len(misses),
                "positive_below_all_lane_threshold_misses": len(low),
                "positive_above_or_equal_lane_threshold_misses": len(misses) - len(low),
                "positive_miss_threshold_margin": base._quantiles([
                    float(row["max_threshold_margin"]) for row in misses
                ]),
                "negative_worlds": len(negatives),
                "negative_settled_exit_events": int(negative_events),
                "negative_threshold_margin": base._quantiles([
                    float(row["max_threshold_margin"]) for row in negatives
                ]),
                "confirmation_pass": passed,
            }

        confirmed = all(
            summary["confirmation_pass"] for summary in summaries.values()
        ) and len(summaries) == len(PROTOCOL["total_gap_ms_arms"])
        result = {
            "schema_version": 1,
            "kind": "passage_subject_handoff_gap_confirmation_v2_result",
            "date": "2026-11-06",
            "decision": (
                "mechanism_confirmed_authorize_focused_representation_challenger"
                if confirmed
                else "mechanism_not_confirmed_do_not_train_on_handoff_gap"
            ),
            "arm_summary": summaries,
            "mechanism_confirmed": confirmed,
            "pairing_proof": _pairing_proof(),
            "freeze": {
                "path": str(FREEZE.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(FREEZE),
            },
            "helper_sha256": sha256_file(Path(__file__)),
            "reviewed_real_used": False,
            "model_selection": False,
            "production_action": "none_P065_retained",
            "seed_disposition": "fresh confirmation seed consumed; do not reuse",
        }
        _write(RESULT, result)
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    payload = freeze() if args.freeze else run()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
