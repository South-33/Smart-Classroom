"""Replay cumulative-count V1 after its population-only stop, diagnosis-only.

This wrapper changes no scientific setting. It verifies the frozen V1 helper,
smoke, freeze, and population-rejection receipt, then reruns the exact consumed
train/dev/model seeds. The only bypass is the already-triggered independent-dev
population eligibility exception. Any resulting model metrics are diagnostic
only and cannot authorize holdout, reviewed-real replay, or production use.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pipeline.passage.experiment.burst_cumulative_count_process import run as v1
from pipeline.passage.training.resource_policy import lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-cumulative-count-process-v1-consumed-diagnosis-freeze-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-cumulative-count-process-v1-consumed-diagnosis-20261105.json"
V1_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-cumulative-count-process-v1-freeze-20261105.json"
V1_RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-cumulative-count-process-v1-result-20261105.json"
V1_SMOKE = ROOT / "pipeline/passage/benchmark/receipts/burst-cumulative-count-process-v1-smoke-20261105.json"
TMP_RESULT = ROOT / ".codex/burst-cumulative-count-process-v1-consumed-diagnosis.tmp.json"


def _v1_failure() -> dict[str, Any]:
    payload = json.loads(V1_RESULT.read_text(encoding="utf-8"))
    if payload.get("failure_stage") != "dev_generation":
        raise RuntimeError("V1 no longer has the expected dev-population stop")
    failure = payload.get("failure") or {}
    message = str(failure.get("message", ""))
    if "dev_multi" not in message or "dev_local_double_two" not in message:
        raise RuntimeError("V1 population failure no longer matches the diagnosed gates")
    return payload


def _freeze_payload() -> dict[str, Any]:
    v1_freeze = json.loads(V1_FREEZE.read_text(encoding="utf-8"))
    _v1_failure()
    helper_sha = sha256_file(Path(v1.__file__))
    if helper_sha != v1_freeze.get("helper_sha256"):
        raise RuntimeError("active cumulative-count helper does not match frozen V1")
    return {
        "schema_version": 1,
        "kind": "passage_burst_cumulative_count_process_v1_consumed_diagnosis_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_consumed_seed_replay",
        "diagnosis_only": True,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": "Did the already-trained cumulative-count V1 objective contain useful close-event signal before its independent-dev population eligibility stop?",
        "only_bypass": "Skip only _require_population(train_population, dev_population) after regenerating and recording the exact consumed V1 dev population. No other population, model, objective, threshold, decoder, or scoring setting changes.",
        "authorization": "None. Candidate/baseline metrics from this replay are diagnosis only. A favorable result can justify a separately frozen fresh qualification attempt but cannot authorize holdout, reviewed-real replay, or production.",
        "v1_helper_sha256": helper_sha,
        "v1_freeze_sha256": sha256_file(V1_FREEZE),
        "v1_result_sha256": sha256_file(V1_RESULT),
        "v1_smoke_sha256": sha256_file(V1_SMOKE),
        "wrapper_sha256": sha256_file(Path(__file__)),
        "consumed_seeds": {
            "technical": v1.TECHNICAL_SEED,
            "train": int(v1.PROTOCOL["train_seed"]),
            "dev": int(v1.PROTOCOL["dev_seed"]),
            "model": int(v1.PROTOCOL["model_seed"]),
        },
        "expected_failed_gates": {
            "dev_multi": {"observed": 31, "required": 32},
            "dev_local_double_two": {"observed": 6, "required": 10},
        },
    }


def _write_freeze() -> None:
    if FREEZE.exists():
        raise FileExistsError(f"refusing to overwrite {FREEZE}")
    FREEZE.write_text(
        json.dumps(_freeze_payload(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "v1_helper_sha256",
        "v1_freeze_sha256",
        "v1_result_sha256",
        "v1_smoke_sha256",
        "wrapper_sha256",
        "consumed_seeds",
        "expected_failed_gates",
        "only_bypass",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"consumed diagnosis freeze mismatch: {key}")

    TMP_RESULT.parent.mkdir(parents=True, exist_ok=True)
    TMP_RESULT.unlink(missing_ok=True)
    original_result = v1.RESULT
    original_require_population = v1._require_population
    bypass_calls: list[dict[str, Any]] = []

    def bypass_population(train: dict[str, Any], dev: dict[str, Any]) -> None:
        try:
            original_require_population(train, dev)
        except RuntimeError as error:
            message = str(error)
            expected = freeze["expected_failed_gates"]
            observed_multi = int(dev["multi"])
            observed_local_double = int(
                dev["by_pattern"]["local_double_exit"]["two"]
            )
            if (
                "['dev_multi', 'dev_local_double_two']" not in message
                or observed_multi != int(expected["dev_multi"]["observed"])
                or observed_local_double
                != int(expected["dev_local_double_two"]["observed"])
            ):
                raise RuntimeError(
                    "consumed diagnosis saw a different dev population failure"
                ) from error
            bypass_calls.append(
                {
                    "message": message,
                    "dev_multi": observed_multi,
                    "dev_local_double_two": observed_local_double,
                }
            )
            return
        raise RuntimeError(
            "consumed diagnosis expected the frozen V1 dev population failure"
        )

    try:
        v1.RESULT = TMP_RESULT
        v1._require_population = bypass_population
        replay = v1._run()
    finally:
        v1.RESULT = original_result
        v1._require_population = original_require_population

    if len(bypass_calls) != 1:
        raise RuntimeError(
            f"expected exactly one V1 dev-population bypass, got {len(bypass_calls)}"
        )
    generated = json.loads(TMP_RESULT.read_text(encoding="utf-8"))
    if generated.get("dev_population") != replay.get("dev_population"):
        raise RuntimeError("temporary replay receipt diverged from returned result")

    result = {
        **generated,
        "kind": "passage_burst_cumulative_count_process_v1_consumed_diagnosis",
        "decision": (
            "diagnostic_signal_present"
            if bool((generated.get("acceptance") or {}).get("pass"))
            else "diagnostic_signal_insufficient_or_unsafe"
        ),
        "diagnosis_only": True,
        "qualification_authorized": False,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "population_bypass": bypass_calls[0],
        "source_v1_result_sha256": sha256_file(V1_RESULT),
        "source_v1_freeze_sha256": sha256_file(V1_FREEZE),
        "wrapper_sha256": sha256_file(Path(__file__)),
        "policy": (
            "Exact consumed V1 train/dev/model replay for diagnosis only. The only bypass is "
            "the already-triggered frozen dev-population eligibility exception. No setting "
            "selection, holdout, reviewed-real replay, production change, or seed reuse is authorized."
        ),
    }
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    TMP_RESULT.unlink(missing_ok=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    lower_current_process_priority()
    if args.freeze:
        _write_freeze()
        print(json.dumps({"freeze": str(FREEZE)}, sort_keys=True))
        return
    result = _run()
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "selected_epoch": result.get("selected_epoch"),
                "baseline_overall": (result.get("baseline_dev") or {}).get("overall"),
                "candidate_overall": (result.get("candidate_dev") or {}).get("overall"),
                "result": str(RESULT),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
