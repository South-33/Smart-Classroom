# Guest Memory and Template Quality

**Status (July 2026): design record; baseline implemented, field validation incomplete.**

This document owns the product rationale, current implementation shape, risk model, and remaining validation backlog for short-term guest memory. The baseline is implemented in `src/smartcampus/guest_memory.py`, integrated after student matching, persisted by the shared runtime, and exposed in the desktop identity-profile surface. It remains disabled by default for the pilot.

## Product Idea

SmartCampus can label unknown people during a tracker lifetime. Those tracker-local labels are temporary, for example `Unknown-1`, `Unknown-2`, and so on. When explicitly enabled, the guest-memory layer can assign a durable pseudonymous label if an unknown person leaves and later returns.

The implemented feature is **short-term guest memory**:

- enrolled students are still recognized normally
- tracker-local unknowns are shown as `Unknown-1`, `Unknown-2`, and so on
- remembered unknown people can become pseudonymous guests, such as `Guest-0008`
- a returning unknown person can be matched back to the same guest label
- weak guest profiles can improve over time as better face samples are observed
- stable guest profiles stop updating aggressively
- guest memory expires according to a retention policy

The offline profile-quality report in `src/smartcampus/profile_quality.py` and `tools/rate_identity_profiles.py` scores existing guest/enrollment templates without changing live capture behavior. Use it to calibrate thresholds on local camera data before treating automatic add/replace decisions as field-proven.

The concept is not "the system knows who this person is." It is closer to "this looks like the same unknown visitor we saw earlier."

## Has This Been Done Before?

Yes. The exact product wording varies, but the pattern is well established.

Photo apps use **face grouping**: they cluster similar faces into person groups and improve those groups with user feedback. Security camera systems often have similar unknown-face grouping and training flows. Research uses terms like **template-based face recognition**, **face set recognition**, **open-set face recognition**, **open-world re-identification**, and **adaptive biometric template update**.

The user's mental model of "this person has 12 embeddings; do those make a 100% profile?" maps closely to **template quality** or **face set quality**. A template is the saved identity profile for one person, built from one or more embeddings or face images.

The research lesson is important:

```text
More samples can improve recognition,
but only if the samples are clean, live, consistent, and diverse.
```

Twelve blurry copies of the same frontal frame are not a perfect template. Three sharp, live, diverse samples may be stronger. One wrong-person sample can poison the profile.

## SmartCampus Fit

This feature fits the current project because the pipeline already has most of the important building blocks:

- AdaFace embeddings
- liveness/PAD before identity acceptance
- track-level identity state
- repeated evidence before locking a label
- top-two margin checks
- backend-isolated enrollment stores
- quality scoring for enrollment samples
- duplicate and outlier pruning during enrollment

The new concept should not replace student enrollment. It should sit beside it as a separate guest-memory layer with stricter rules and shorter retention.

## Core System Shape

At a high level, identity should flow like this:

```text
camera frame
-> person tracking
-> face detection
-> liveness/PAD
-> face embedding
-> student identity check
-> guest identity check
-> temporary unknown handling
-> optional guest profile update
```

Student identity should always win. Guest memory should only be considered when the student result is unknown or not strong enough to accept.

The guest layer should have its own memory store, separate from student enrollment. It should remember labels, embeddings, profile strength, first/last seen time, state, and expiration metadata.

## Profile Strength, Not Confidence

The useful product concept is **Profile Strength**.

Avoid calling it "embedding confidence" or "100% correct." A face model does not truly know that an identity is perfect. What the system can estimate is how useful and trustworthy a saved template is for future matching.

A reasonable mental model:

```text
Guest-0008 profile strength: 91
Meaning: this guest profile has enough clean, live, diverse, consistent samples.

Guest-0009 profile strength: 52
Meaning: this profile is usable but still weak; keep collecting better samples.

Guest-0010 profile strength: 24
Meaning: temporary/low trust; do not rely on it yet.
```

The score should be a heuristic, not a probability.

Good inputs for profile strength:

- face sample quality: detection score, blur, brightness, face size
- useful sample count: accepted non-duplicate samples only
- diversity: pose, distance, lighting, time separation
- consistency: embeddings should cluster around the same identity centroid
- liveness reliability: only live samples should count
- match separation: the guest should be clearly separated from students and other guests
- staleness: old temporary profiles should lose trust over time

The score should reward **quality plus diversity plus consistency**, not raw sample count.

## Guest Profile Lifecycle

A guest profile should move through states instead of becoming trusted immediately.

```text
temporary -> candidate -> usable -> stable -> expired
```

Suggested meaning:

- **temporary**: current run/track only; not saved yet
- **candidate**: enough evidence to save briefly, but still weak
- **usable**: can be shown as a returning guest when the match is strong
- **stable**: high profile strength; only update with clearly better samples
- **expired**: no longer used for matching and ready for cleanup

This gives the system room to get smarter without pretending every unknown face is immediately reliable.

## Update Philosophy

The system should not add every embedding it sees. That is the main way this design fails.

Guest memory should update only when a new sample is useful. A useful sample is:

- live, not spoof or uncertain
- high enough quality
- not a near-duplicate of existing samples
- consistent with the current guest profile
- not suspiciously close to another student or guest
- helpful for diversity or stronger template quality

Once a profile is stable, the system should mostly freeze it. Future updates should replace weaker samples only when the new sample is clearly better.

This turns the feature into **curated self-improvement**, not uncontrolled accumulation.

## Main Risk: Template Poisoning

The biggest technical risk is template poisoning. That means the profile gets worse because bad samples are added.

Common poisoning paths:

- the wrong person is matched and added to a guest profile
- low-quality samples dilute the profile
- many near-duplicate frames inflate the score without adding useful information
- spoof or uncertain liveness samples enter the guest store
- a guest profile drifts too close to a student identity

The system design should assume this can happen and make it hard:

- require liveness before guest updates
- use stricter thresholds for guest memory than student recognition
- require a margin from both students and other guests
- cap the number of stored guest samples
- replace weak samples instead of appending forever
- track why a sample was accepted
- let operators delete, block, or eventually merge guest profiles

## Privacy Shape

Even anonymous guest labels are biometric memory. The design should treat them carefully.

Safer defaults:

- guest memory disabled or short-retention by default
- separate guest memory from student enrollment
- no raw face crops by default
- clear retention period
- easy clear/delete action
- never call guests "identified"
- use language like `Guest-0008`, `Returning guest`, or `Guest-0008?`

The safer product shape is bounded short-term continuity, not indefinite silent storage of everyone who passes the camera.

## Current Implementation and Validation Backlog

The store, usefulness/profile-strength scoring, retention cleanup, shared-observation pipeline integration, runtime persistence, identity-profile UI, and deterministic tests are implemented. Guest matching runs only after student matching fails or holds and consumes the existing quality/PAD/AdaFace observation; it never launches a second face pipeline and never stores raw crops by default. `tools/rate_identity_profiles.py` provides offline profile inspection.

Before enabling the feature, add a repeated-visitor replay harness using local camera clips and report false merges, missed returns, duplicate inflation, student-conflict rejections, retention behavior, and threshold sweeps. Any optional debug crops must remain explicit and local-only under ignored output. Privacy review and a clear operator delete/clear flow are also required.

## Open Validation Decisions

Resolve these from field evidence before enabling guest memory:

- default retention period: same-day, 24 hours, 7 days, or deployment-specific
- whether retention should persist across app restarts in the deployment privacy model
- whether guest labels should be global or room/camera scoped
- how much operator control is needed for delete, block, merge, or rename
- whether to add a model-native quality estimator such as MagFace, SER-FIQ, OFIQ, or FaceQnet later
- how profile strength should be calibrated against real SmartCampus footage

## Source Notes

- NIST FATE Quality describes face image quality as properties related to face recognition failure and recognition utility: https://pages.nist.gov/frvt/html/frvt_quality.html
- ISO/IEC 29794-5:2025 is the face image data biometric sample quality standard: https://www.iso.org/standard/81005.html
- OFIQ is an open-source reference direction for ISO/IEC 29794-5 face image quality: https://www.eulisa.europa.eu/activities/research-and-innovation/ofiq
- AdaFace is the current SmartCampus recognizer family and is designed for quality-adaptive face recognition: https://arxiv.org/abs/2204.00964
- MagFace learns a face representation where feature magnitude can be used as a quality signal: https://arxiv.org/abs/2103.06627
- SER-FIQ estimates face image quality from embedding robustness under stochastic model behavior: https://arxiv.org/abs/2003.09373
- FaceQnet predicts face image suitability for recognition: https://arxiv.org/abs/1904.01740
- CR-FIQA estimates face image quality from relative classifiability and is another learned quality-model reference point: https://openaccess.thecvf.com/content/CVPR2023/html/Boutros_CR-FIQA_Face_Image_Quality_Assessment_by_Learning_Sample_Relative_Classifiability_CVPR_2023_paper.html
- FaceCoresetNet directly matches the "multiple embeddings form one strong template" idea by balancing quality and diversity for face set recognition: https://arxiv.org/abs/2308.14075
- Pooling Faces studies template-based face recognition by pooling multiple face images and considering quality/head-pose partitions: https://www.cv-foundation.org/openaccess/content_cvpr_2016_workshops/w4/papers/Hassner_Pooling_Faces_Template_CVPR_2016_paper.pdf
- Open-set face recognition covers the known-people-plus-unknown-people recognition setting: https://arxiv.org/abs/2308.07445
- Self-Adaptive Gallery Construction for Open-World Person Re-ID covers clustering unknown data and updating known galleries: https://www.mdpi.com/1424-8220/23/5/2662
- Biometric template update under facial aging discusses continuous template updating as a way to adapt templates over time: https://research.edgehill.ac.uk/en/publications/biometric-template-update-under-facial-aging/
- Biometric Backdoors discusses risks against self-updating biometric systems, including poisoned updates: https://arxiv.org/abs/1905.09162
- Google Photos face grouping is a product example of grouping similar faces and letting users correct groups: https://support.google.com/photos/answer/6128838
- Apple People in Photos is a product example of on-device person recognition and user confirmation: https://machinelearning.apple.com/research/recognizing-people-photos
- Frigate face recognition is a security-camera-oriented product example with unknown scoring/training concepts: https://docs.frigate.video/configuration/face_recognition/
