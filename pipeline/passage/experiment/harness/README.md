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

## Person-credit pretraining gate and selective replay

The 2026-11-08 person-pair trials repeatedly rebuilt all census worlds and
trained against a supposedly strict set of 23 positive rescue pairs. A later
actor-ID audit found **7 of the 23 credited a different person's crossing**.
There were only 16 correct pair credits in 8 independent physical worlds.

Use [`person_credit_gate.py`](person_credit_gate.py) **before** fitting new
person-level rescue models. Freeze the new train population, its code/source
hashes, and gate thresholds first. Generate complete offline actor-credit
evidence for every canonical positive. The gate requires correct source,
destination, and credited event person; groups clean/ghost intervention arms
as one physical world; counts multi-person negative worlds; and rejects a
missing or contradictory credit. It returns only corrected Boolean training
targets, not synthetic actor IDs. Default minimums are 25 actor-correct
positive pairs in 20 distinct worlds, four distinct close-double-exit worlds,
and 20 multi-person negative worlds. A new experiment must freeze any revised
minimums *before* creating its data.

```python
from pipeline.passage.experiment.harness.person_credit_gate import (
    require_actor_credit_pretraining, PersonCreditContract,
)

report, labels = require_actor_credit_pretraining(
    frozen_train_pair_rows, complete_offline_actor_credit_rows,
    contract=PersonCreditContract(training_world_prefix="my-frozen-train"),
)
# Train only after successful qualification, using `labels` as corrected
# targets and runtime-causal features (never the actor-credit identity rows).
```

For the previously consumed 719-row trial, the archived actor-credit receipt
does **not** contain per-row actor labels. It can be checked retrospectively,
but must never be used to build a newly approved model:

```powershell
.\.venv\Scripts\python.exe -m pipeline.passage.experiment.harness.person_credit_gate `
  --training-data pipeline/passage/experiment/person_pair_utility/output/trajectory-train-v1.json `
  --legacy-credit-result pipeline/passage/benchmark/receipts/person-pair-actor-credit-v2-result-20261108.json `
  --legacy-credit-freeze pipeline/passage/benchmark/receipts/person-pair-actor-credit-v2-freeze-20261108.json
```

Exit `2` is the expected failure: 16 actor-correct positives and eight
physical worlds do not qualify for training. Exit `0` requires a new,
fully verified training population.

To investigate already-consumed worlds without rebuilding every census case,
use [`selected_pair_worlds.py`](selected_pair_worlds.py):

```python
from pipeline.passage.experiment.harness.selected_pair_worlds import (
    select_consumed_training_cases,
)

selected_cases = select_consumed_training_cases(frozen_train_world_ids)
```

The selector preserves the original seed streams, P065-visible runtime tape,
source labels, and clean/ghost intervention semantics. It refuses unknown
IDs and all other splits. The paired full-versus-selected replay benchmark
(`python -m pipeline.passage.experiment.harness.benchmark_selected_pair_worlds`)
must verify exact tape, neural feature, and P065 logit equality before claiming
a speedup. These helpers do not replace real prediction-blind validation or
independent tests and do not change Jetson production code.

**Measured replay trial:** The
[2026-11-08 benchmark receipt](../../benchmark/receipts/passage-harness-selected-replay-v1-20261108.json)
compared three already-consumed cases (clean and ghost close-double-exit,
plus multi-person crossing). The selected-only build took **3.419 s** versus
**330.886 s** for the original 298-case census (**96.77×** for this targeted
case). Runtime tapes, synthetic labels, neural feature tensors, P065 inputs,
and actual P065 logits were identical. This speedup applies to focused
replays; full-population generation and training are not accelerated by the
same factor. Recheck source bindings when investigating a new model or
synthetic population.
