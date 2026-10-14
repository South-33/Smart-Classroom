# Face Identity Gallery — Research and Pilot Plan

**Status:** Offline pilot evaluation available; live gallery **not yet validated or approved**. **Updated:** 2026-10-14.

## Goal

Use the existing classroom cameras and face-recognition pipeline to gradually build **useful, reviewable face profiles** for people who are not yet enrolled. With appropriate authorization, a person could accumulate good, varied face samples during normal visits; an administrator could later confirm the person and assign a name without repeating a full guided capture.

The goal is **reliable identity evidence with little extra work**, not a face database containing every person the cameras ever see. The system must be comfortable saying *unknown* or *uncertain*.

**Success looks like:** fewer manual enrollment steps; clear evidence for an administrator; no uncontrolled mixing of identities; negligible effect on the pilot's primary camera, recognition, attendance, and recording work.

## Where this fits today

The production flow is already **two cameras → YOLO person detection → TrackTrack → YOLO pose/face geometry → MiniFAS PAD → AdaFace embeddings → recognition**. The engine owns the models, camera frames, and scheduling; the recorder and UIs consume its outputs. See [pipeline/pipeline.md](pipeline/pipeline.md) and [jetson/jetson.md](jetson/jetson.md).

Important existing pieces:

- [Live recognition](pipeline/production/recognition/live.py) already gates faces, queues PAD/embedding work, confirms identities from repeated evidence, and periodically rechecks confirmed tracks.
- [Face crops](pipeline/production/recognition/pose_face_crop.py) reuse YOLO pose and defer expensive crop work until needed. Pose and face direction are **estimates**, not exact 3D measurements.
- [Guided enrollment](pipeline/production/recognition/enrollment_video.py) already scores blur, brightness, pixel size and confidence; checks duplicate embeddings; records view categories; and selects grouped identity templates.
- [Identity storage](pipeline/production/recognition/identity.py) already stores sample provenance, quality-related metadata, embeddings, and derived templates. Distinct embedding model/color namespaces must remain separate.
- The live Jetson has limited spare compute, especially when many people are present. Reuse existing model results and the current scheduler before considering more inference.

### What the current data tells us — and what it does not

A read-only inspection of the Jetson's saved enrollment registry on October 14 found **six enabled identities in the current RGB AdaFace namespace**, each with seven guided source samples and four derived templates. Among those six, the largest pairwise similarity between different identities' templates was about **0.244**; all 42 saved source samples preferred another sample from their own identity over samples from other identities in a simple leave-one-out comparison. An older, separate embedding namespace contained one additional identity and must not be mixed with the current namespace.

**Interpretation:** the saved *guided enrollment* examples look well separated. This does **not** measure spontaneous doorway capture, unknown-visitor matching, future false merges, PAD accuracy, or performance with hundreds of profiles. No conclusion about real-world automatic enrollment accuracy follows from six identities.

The pilot already has actual recordings. **That is our main advantage.** Use representative, authorized footage to find out what the system can really capture before writing a larger feature.

### First measured pilot evidence (October 14)

The read-only [pilot gallery evaluator](pipeline/production/recognition/pilot_gallery_eval.py) now reproduces the guided enrollment sanity check without printing names or vectors. For the six current identities, **42/42** individual saved source samples had a closer *other sample from the same guided enrollment* than from any other enrolled identity; same-person nearest-sample similarities ranged from about **0.714** to **0.895**, and the highest competing-person score was about **0.254**. This is **not a cross-visit accuracy result**.

Local recording sidecars show why natural face-capture coverage needs measurement, not assumption. For three examples with tracked people and some face evidence:

| Recorded pilot session | Camera-track IDs observed | IDs with any saved face box | IDs with a face box at least 50 px |
| --- | ---: | ---: | ---: |
| 2026-09-23, first recorded window | 31 | 5 | 4 |
| 2026-09-23, second recorded window | 47 | 16 | 10 |
| 2026-10-05, recorded window | 19 | 9 | 9 |

A fourth tracked session (2026-10-06) had **17 camera-track IDs but no face boxes in its sidecar**. These are **different historical pipeline versions and selected recording frames**, not a matched current-production detection-rate comparison. Track IDs can change or represent the same person more than once. Recorded face boxes can also be reused across frames; neither a track count nor a face-box row count measures unique usable embeddings. The initial coverage check still tells us there are real examples worth reviewing, and that not every recorded person yields useful face evidence.

An additional **exploratory, same-enrollment-only** check found a rank correlation of about **+0.47** between the existing sample quality score and the nearest other same-person sample similarity, compared with about **−0.26** for AdaFace norm alone. Head angle, image conditions and sample selection confound both figures; neither predicts cross-visit recognition quality yet. Choosing **one** anchor per identity by quality score, AdaFace norm, or frontal view produced the same **36/36** correct top-1 results on the remaining guided samples. This easy dataset **cannot choose an optimal scoring method**; in particular, a higher norm should not be assumed to always produce a better gallery sample. No extra quality model is justified by these results.

## The failure we must prevent

One wrong association can cause an escalating failure: a stranger's embedding enters a profile, then resembles a third person's sample, then makes later incorrect updates look plausible. More embeddings do not necessarily mean more independent evidence. Consecutive frames of the same bad crop are not independent confirmations.

The design should make **false merging much harder than creating duplicate provisional profiles**. A duplicate can be reviewed later. A contaminated identity can affect every subsequent visit.

Initial rules worth preserving:

1. **Official enrolled identities are authoritative.** Do not silently add or replace their trusted embeddings. A refresh needs deliberate review and a reversible change.
2. **Keep three distinct concepts:** a temporary camera track, an anonymous/provisional profile, and a confirmed enrolled identity. A track ID is not a cross-visit identity.
3. **No automatic profile-to-profile merge.** Especially avoid transitive rules such as “A resembles B and B resembles C, so A equals C.”
4. **Do not let uncertain new samples redefine the reference used to accept later samples.** Keep stable anchors separate from replaceable, lower-trust observations. Only explicitly approved evidence may change trusted references.
5. **Search for contradictions.** Compare against competing profiles; consider simultaneous distinct tracks, tracker switches, bad crops, PAD uncertainty, and competing near-matches. Prefer abstention to a forced answer.
6. **Every association is explainable and reversible.** Preserve the source time, camera, quality signals, match evidence, model version, and reason for the decision.

These are safety properties and working hypotheses, not a claim that one score threshold can guarantee identity.

## What to score

Do **not** collapse everything into a single “person is 95% good” number. Keep separate signals with different purposes:

| Question | Useful evidence | What it decides |
| --- | --- | --- |
| Is this face image usable? | Native face pixels/eye span, landmark confidence, blur, exposure, clipping, AdaFace embedding norm | Discard or rank a capture |
| Is it probably the same person? | Similarity to **stable** references, competing-profile scores/margins, agreement across independent visits, track contradictions | Suggest association, or abstain |
| Does this profile cover useful views? | Coarse front/side/vertical categories, pose reliability, diversity, camera conditions | Which view is missing or weak |
| Would this sample improve anything? | Better quality than a comparable saved view, meaningful diversity, correct identity evidence | Ignore, retain provisionally, or propose replacement |

Start with the signals the pipeline already computes. AdaFace feature norm is a useful **relative** quality cue, but is not an identity probability. Likewise, a large sharp crop can still show the wrong person. YOLO pose helps with broad view selection but does not supply perfect yaw/pitch; do not add extra head-pose inference until measured capture errors justify it.

An initial gallery could hold a **small, bounded, diverse set** of observations rather than all frames or an obligatory eight to ten crops. Capacity, pose buckets, and replacement rules should follow the pilot data, not an arbitrary quota. Favor varied, consistently identified samples over repeated frontal near-duplicates.

## Working architecture, only if the data supports it

The simplest likely extension is a **shadow gallery attached to the existing completed face results**, not a second detection or GPU pipeline:

1. Existing recognition and PAD run as they do now. Official identity and attendance behavior do not change.
2. For an eligible, authorized face that remains unknown or uncertain, record a **bounded candidate observation**. Do not assume a low enrolled-match score proves a new identity.
3. Evaluate the observation against stable provisional references and all credible competitors. A tentative link is not a trusted update.
4. Retain only evidence that meaningfully improves view coverage and passes identity-consistency checks. Ambiguity, poor PAD evidence, or a competing match means **no automatic enrollment update**.
5. Show provisional groups and supporting evidence for administrator confirmation, separation, or explicit merge. Promotion to a named identity uses the existing authoritative enrollment owner.

Prefer temporary in-memory candidates and a modest local evidence store only when necessary. Avoid persistent raw-crop collections, unlimited queues, retraining, an additional live recognizer, a vector database, and new services without a demonstrated need. A few hundred identities are not, by themselves, a reason for a vector database.

## Research baseline and the remaining unknowns

Published work gives useful direction, **not transferable SmartCampus thresholds**:

- [AdaFace, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Kim_AdaFace_Quality_Adaptive_Margin_for_Face_Recognition_CVPR_2022_paper.html): feature norm can reflect image quality. It does not prove identity or useful view diversity.
- [NIST FRTE 1:N](https://pages.nist.gov/frvt/html/frvt1N.html): distinguish wrong matches for people **absent** from the gallery (false positive identifications) from missed returns (false negatives). Gallery size and operating threshold matter.
- [ISO/IEC 29794-5:2025](https://www.iso.org/standard/81005.html) and [OFIQ](https://github.com/BSI-OFIQ/OFIQ-Project): structured face-image quality assessment exists; assess it offline before deciding to add another quality model.
- [Biometric Backdoors / Template Poisoning, EuroS&P 2020](https://arxiv.org/abs/1905.09162): automatic template updates can drift and become vulnerable to contamination. Immutable trusted references and controlled promotion directly address this risk.

Questions the **pilot footage** must answer:

- How often do people naturally present a face large and clear enough for useful AdaFace matching? Are side views actually reliable with our present crop geometry?
- How do similarity scores differ for the *same person across visits* versus *different people*, including unknown people who are not in the gallery?
- How often does TrackTrack switch IDs, or does pose/PAD fail in a way that could join two people?
- Does feature norm, existing image quality, pose diversity, or a simple combination best predict a useful held-out match?
- How many **distinct useful** samples per person are enough? Does keeping additional angles improve results, or merely increase storage and risk?
- What happens when the gallery grows beyond the six currently enrolled identities? How much uncertainty and admin review should we accept to avoid false merges?
- How much new work fits under actual Jetson busy/overload conditions without harming camera freshness, PAD, enrollment, or recording?
- What data collection, consent/authorization, retention, access, and deletion rules apply to **unenrolled** visitors? Anonymous embeddings remain biometric data.

## Pilot-first work plan

### 1. Establish truth before tuning

Use a **small, representative sample of existing, authorized recordings**, including different days, views, lighting, traffic levels, and camera paths. Label which visits belong to the same person and which people must remain distinct; include identities absent from the current gallery. Keep source-frame/time provenance and review uncertainty. Do not treat Passage output or current face labels as infallible ground truth.

Split evaluation by **visit/session or day**, not by adjacent frames. The test visits must not also supply the reference gallery. Preserve a held-out set before selecting thresholds or comparing approaches. Begin small, then deliberately add hard examples. Do not build a large annotation project before checking whether the first sample answers the main questions.

**Available read-only tooling:** Run these commands from the repository root; they use the existing virtual environment and do not access cameras or alter enrollment:

```powershell
.\.venv\Scripts\python.exe -m pipeline.production.recognition.pilot_gallery_eval inventory pipeline/production/recording/data
.\.venv\Scripts\python.exe -m pipeline.production.recognition.pilot_gallery_eval review pipeline/production/recording/data
.\.venv\Scripts\python.exe -m pipeline.production.recognition.pilot_gallery_eval registry data/runtime/enrollment_registry.json
```

`inventory` counts the recording evidence. `review` selects a small number of promising **session, camera, track ID, sample-index** moments to inspect using the existing recording viewer; it does not assign identities or export crops. `registry` checks separation between stored guided samples. Run on the Jetson or provide the local registry path as appropriate. All outputs avoid saved identity names and raw vectors.

Once a human reviewer has verified the relevant identities and the existing models have produced fresh embeddings for distinct visits, put the **private** observations in an ignored local JSONL. Each line must have `encounter_id`, `capture_group_id` (recording/session/day), pseudonymous `person_id`, `split` (`reference` or `probe`), `reviewed: true`, exact `backend` namespace, and a numeric `embedding` array. Multiple rows per encounter are permitted. Capture groups cannot occur in both splits. Then run:

```powershell
.\.venv\Scripts\python.exe -m pipeline.production.recognition.pilot_gallery_eval visits data/private/reviewed_face_visits.jsonl
```

This reports separate **per-encounter** known-correct, known-wrong, abstained, nonmember-false-match, and nonmember-rejected counts across experimental threshold/margin combinations. It holds reference vectors fixed. Do not interpret these diagnostics as calibrated recognition probabilities or use their threshold grid in production without further validation. A human-confirmed review label and an embedding extracted from the *actual source face* are still necessary; the sidecars alone cannot supply either.

### 2. Measure the existing approach offline

Replay those windows through the real production models or reuse already trustworthy embeddings and crop evidence where possible. Start with plain cosine similarity, existing quality metadata, coarse view categories, and a stable-reference matcher. Inspect false associations and missed repeat visits **per visit**, not per correlated frame. Review challenging examples and capture why they failed.

Compare a few understandable policies only: a single stable reference, a small set of stable diverse references, and quality-aware candidate selection. Treat clustering as a **review suggestion**; do not automatically merge saved profiles. Keep thresholds experimental until unknown-person false matches and gallery-size effects have enough evidence. Zero observed errors in a tiny test does not establish safety.

### 3. Decide whether more technology is earned

Use the failure evidence to choose the smallest fix:

- **Good crops but identity confusion:** improve reference selection, abstention, or matching policy; not necessarily the recognizer.
- **Bad pose/crop coverage:** inspect geometry and alignment first; trial a richer landmark or face model **offline** only if it clearly helps.
- **Quality ranking predicts poorly:** compare OFIQ or another FIQA method **offline** against the existing metadata before adding a live model.
- **Too much extra GPU work:** reuse existing embeddings, reduce unnecessary capture and storage, or defer work; protect the current camera deadline.
- **Not enough reliable footage:** keep assisted/guided enrollment rather than pretending continuous capture solves it.

Prefer an explicit **no-build** decision to an unmeasured feature.

### 4. If viable, run a shadow pilot

Add only the smallest observation/gallery owner needed. It proposes temporary profiles and logs decisions, without changing official recognition, attendance, enrolled templates, or live identity locks. Keep work bounded and low priority. Use source-timed evidence, clear rejection reasons, retention/deletion controls, and a simple way to review/undo a mistaken association. Measure the full Jetson appliance under real load and compare with the unchanged baseline.

### 5. Enable limited, reviewed value

First expose **admin-assisted confirmation**, not automatic promotion or cross-profile merges. Consider automatic replacement of *non-authoritative gallery samples* only after separate held-out visits demonstrate that it improves recognition without an unacceptable increase in false associations. Keep trusted anchors and named enrollments frozen by default. Recheck accuracy as the number of profiles grows.

## Decision and stop conditions

Proceed only if the evidence shows **real value over today's guided enrollment**, with acceptable wrong-association risk and measurable compute/storage cost. Report, at minimum:

- Wrong cross-person links and mistaken sample admissions; distinguish these from duplicate profiles.
- Successful recognition of held-out repeat visits and rejected unknown visitors.
- Quality/view coverage achieved per person over time, and how often an admin needs to correct a suggestion.
- Added CPU/GPU time, queues, source age, processed FPS, PAD completion and recording behavior on the Jetson.

Use realistic confidence intervals and hard examples. Do not pick an apparently precise risk target or hard-code thresholds before the pilot establishes a meaningful baseline. If identity association cannot be made safely, ship **quality-ranked capture suggestions and assisted enrollment only**. That is still a useful result.

## Guardrails for any later implementation

- Never automatically merge two persistent profiles or promote a provisional identity to a confirmed name.
- Never let a low-trust observation alter the trusted reference that approved it; preserve original evidence and rollback.
- Keep PAD failures, uncertain matches and tracking contradictions out of trusted reference updates; a current live PAD pass is not by itself sufficient evidence for permanent storage.
- Use existing data/model owners and deadline-aware scheduling; no separate camera reader, Jetson inference service, or duplicate embedding registry.
- Treat face crops, vectors, timestamps, profile links, and source media as controlled biometric information. Use authorized data, minimal retention, restricted access, and deletion that covers derivatives.
- Keep pilot data and evaluation evidence out of Git. Document policy and validated conclusions here; keep implementation details with [the pipeline owner](pipeline/pipeline.md) if work is accepted.

**Next concrete step:** choose and review a small set of authorized pilot visits, label repeat and non-repeat identities, and get a baseline **cross-visit error/coverage report** using the *existing* stack. That report decides whether the gallery should be built at all and which part, if any, needs a new model.
