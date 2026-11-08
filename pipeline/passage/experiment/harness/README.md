# Passage experiment evidence gate

**Scope:** Laptop-side, synthetic model research only. This tool does not change
the deployed Jetson model, video capture, or the frozen reviewed-real cohort.

## Why

The `helpful-echo-guard-v2` challenger passed its original validation gate
with 304 true positives and 12 false positives versus P065's 304 and 26. The
validation contained **zero helpful-echo cases**, so the requirement to retain
every helpful echo was vacuous. Independent testing found four helpful echoes;
the challenger removed all four and lost four true crossings. This is a bad
validation **population**, not a reason to tune the threshold on that split.

The evidence gate requires, before opening independent data:

* One TP-helping echo in each exact and jittered double-crossing arm.
* Two false-event-causing echoes in each arm.
* At least 20 eligible double-crossing worlds.
* Consistent, explicit source counts, a passing event regression gate, and a
  passing ordinary population gate.

These are **minimum presence** requirements, not proof of statistical
sufficiency. Larger cohorts are advisable for performance claims. A missing
field or absent hard-case arm fails closed. The gate does not read independent
results when deciding qualification.

## Run on a frozen receipt

```powershell
.\dev.ps1 validate passage-evidence --receipt pipeline/passage/benchmark/receipts/helpful-echo-guard-v2-result-20261108.json
```

Exit code `0` allows the selected checkpoint to proceed to independent
testing. Exit code `2` rejects the validation population or model gate. The
JSON output includes which cases are missing and a **train-only, illustrative**
binomial estimate of the chance of seeing a helpful case. The estimate is not
a reliable guarantee for correlated synthetic scenes.

## For a new experiment runner

Before source generation, freeze the required case counts, split seeds,
source hashes and model selection rule. After running the *fixed P065 teacher*
on validation but **before** candidate scoring and before opening independent,
call the source-only check:

```python
from pipeline.passage.experiment.harness.evidence_coverage import (
    audit_helpful_echo_population,
)

coverage = audit_helpful_echo_population(
    validation_population=population,
    validation_helpful=helpful_summary,
    validation_event_effects=event_effects,
)
if not coverage["qualified"]:
    # Write a durable invalid-population receipt; do not continue to independent.
    raise RuntimeError("Validation lacks the predeclared helpful-echo controls")
```

When candidate scoring is complete, call
`require_pre_independent_qualification(validation_receipt)` **before** writing
the selected model and generating any independent cases. It raises
`UnqualifiedValidation` if either the source coverage or the candidate event
gate fails. Persist its detailed error report with the rejected experiment.
Never open independent just because candidate precision improved. **Do not
extend or relabel the consumed validation cohort after the check fails.**
Freeze a new trial with planned sample sizes and new seeds.

This gate is specific to echo-recovery research. Other experiments should
declare their own mechanism-specific hard controls. Fresh prediction-independent,
blind-reviewed school footage is still required for any deployment claim.
