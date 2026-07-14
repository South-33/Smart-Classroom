## Camera Notes

This file is the camera-selection memory ledger for SmartCampus2.

Keep only the durable camera facts we do not want to rediscover.

### Goal

Find the best camera for a real-world doorway face-recognition terminal.

Use case that drives camera choice:
- Indoor doorway terminal
- Slight outdoor exposure is possible because the terminal sits near the entry edge
- Some dust and occasional rain / moisture risk may exist depending on final mounting
- Camera placed near the door-handle side of the doorway, not centered above it
- Camera is slightly tilted toward the middle point of the door rather than pointed straight across
- People can approach from both sides
- Two people entering is normal; three is possible
- Strong daylight / backlight from outside behind subjects
- Need usable face frames while people are walking
- 24/7 multi-year deployment target
- Clean terminal-style hardware is preferred over bulky CCTV
- Subjects may walk very close to the terminal and then pass inward
- Practical subject distance is roughly 0 m to 3 m
- People will often naturally look toward the handle / access point area as they approach, so the camera should take advantage of that natural glance angle

Pipeline context:
- Recognition-first pipeline
- Main recognizer: AdaFace IR101
- Practical camera priority is not "highest megapixels"; it is whether the camera can repeatedly give SCRFD and AdaFace usable face crops under motion and backlight

Operational camera behavior we care about:
- Fast usable face capture from very close range out to about 3 m
- Stable focus when people move quickly across the doorway
- Good performance when multiple people enter at once
- Strong backlight handling
- Acceptable power draw and thermal load for 24/7 operation
- Reasonable survivability once mounted in a near-outdoor doorway terminal

### Main Decision Rule

- Backlight / HDR / exposure behavior matters more than small FOV differences once coverage is already reasonable.
- Prefer official vendor pages, official datasheets, and official sensor docs over reseller comparison blogs when specs conflict.
- Do not choose based on sensor specs alone; the camera has to work as a deployed terminal camera system, including focus behavior, power, thermal load, and light environmental exposure.
- Avoid the indoor shutter-speed trap: a camera only passes if it produces bright-enough face crops at motion-safe fixed exposure times; auto-exposure preview brightness is not evidence because it may simply lengthen shutter/integration time and smear walking faces.

### Shutter-Speed Failure Memory

- The current ELP IMX298 indoor camera is acceptable in casing, FOV, focus, and resolution, but fails when indoor brightness requires long exposure; raising exposure makes faces brighter while lowering effective shutter speed enough to blur walking users.
- Root cause is photon budget, not megapixels: IMX298 has 1.12 um pixels on a 16MP 1/2.8 inch sensor, so each pixel gathers far less light than 2MP low-light sensors with 2.9-4.0 um pixels.
- Frame rate is not the same as exposure time: a 30 fps camera can still expose each frame for roughly 1/30 s in dim light, and that is too slow for sharp face crops on moving people.
- Future indoor camera filters should require large pixels or strong binning, fast lens aperture, manual exposure/gain control, and useful 1080p60 or 720p60+ modes; reject cameras that only look bright by using long exposure, heavy gain, or compressed 1080p30.

### Focus Requirement Memory

- The old setup had autofocus, but autofocus behavior was not trusted enough for this use.
- Manual/fixed focus is currently preferred if it can be set once to cover the real doorway working range.
- The practical focus goal is very close subject capture up to about 3 m, not long-range surveillance.
- Manual/fixed focus is preferred partly because autofocus adds moving parts, long-term wear risk, and another failure mode for a 24/7 high-traffic terminal.
- In a doorway with heavy daily traffic, autofocus hunting or lag is a bigger risk than losing the convenience of automatic refocus.
- A camera that hunts for focus, lags when someone walks close, or loses focus as people cross each other is a bad fit even if the sensor is strong.
- Autofocus is only desirable if it is proven to be very fast, stable, and clearly better than a properly set manual/fixed-focus doorway configuration.

### Environment / Deployment Memory

- This is not a pure lab or indoor-only camera pick.
- The camera may live at the threshold between indoor and slightly outdoor conditions.
- Dust, occasional moisture, and long 24/7 uptime matter.
- Bare-board modules may still be fine, but only if the final terminal enclosure solves the environmental exposure and thermal issues.
- Rugged/IP-rated cameras are useful references, but they are not automatically the right answer if they become too bulky or visually wrong for the terminal.

### Current Baseline

#### ELP-USB16MP01-BV100

Why it matters:
- Current cheap baseline to beat
- Approximate price: $60
- Best current ELP variant for this doorway: 80 degree HFOV

What we believe about it:
- Sony IMX298
- 1/2.8 inch sensor
- 1.12 um pixel size
- Image area about 6.4 mm x 5.3 mm
- USB 2.0 UVC
- MJPEG / YUY2
- Practical live use is centered around MJPEG, with 1080p30 believable and full-res modes bandwidth-limited
- Electronic rolling shutter / frame exposure
- Likely generic ISP tuning
- Likely manual/fixed focus, which is good for this fixed terminal use

Why it is still credible:
- Cheap
- Compact
- Clean enough for terminal design
- Manual/fixed focus is deployment-friendly
- 80 degree variant is the best balance found so far between coverage and face size

Why it is not the endgame:
- USB 2.0 bottleneck
- Likely lossy MJPEG dependence
- Weak confidence in real HDR / WDR behavior
- Generic ISP / seller-spec uncertainty
- Unknown long-term thermal and deployment confidence vs industrial vendors

Cleaned spec notes from the listing-family spec image:
- Model family options:
  - `ELP-USB16MP01-BLC1100` about 63 degree HFOV
  - `ELP-USB16MP01-BV100` about 80 degree HFOV
  - `ELP-USB16MP01-BH100` about 95 degree HFOV
  - `ELP-USB16MP01-BH110` about 107 degree HFOV
  - `ELP-USB16MP01-BH120` about 118 degree HFOV
- Listing says only the lens differs and other parameters are the same across those variants
- Listed max resolution: `4656 x 3496`
- Listed believable mode table:
  - `4656 x 3496` MJPEG `10 fps`, YUY2 `1 fps`
  - `3840 x 2160` MJPEG `10 fps`, YUY2 `1 fps`
  - `2048 x 1536` MJPEG `30 fps`, YUY2 `1 fps`
  - `1920 x 1080` MJPEG `30 fps`, YUY2 `5 fps`
  - `1280 x 720` MJPEG `30 fps`, YUY2 `10 fps`
  - `640 x 480` MJPEG `30 fps`, YUY2 `30 fps`
- Listed controls/features: AEC, AWB, AGC, brightness, contrast, saturation, hue, sharpness, gamma, gain, white balance, backlight contrast, exposure
- Listed min illumination: `0.5 lux`
- Listed current draw: `150 mA to 240 mA`
- Listed working temperature: `-10C to 70C`
- Listed size: `41 x 41 mm`
- Listed cable: standard `3 m`
- Important listing inconsistency: the same table also says `1.95 mm wide angle lens`, while the selected product metadata elsewhere says `3.6 mm`; treat focal length text as low-confidence and trust the variant HFOV table more than the raw mm number

### ELP FOV Memory

- 80 degree is the current best ELP choice for recognition-first use.
- 95 degree is the main coverage-first alternative.
- 63 degree gives better face detail but is riskier for this side-mounted doorway.
- 107 degree and 118 degree are too wide for this recognition-first setup.

Short version:
- Recognition-first: 80 degree
- Coverage-first: 95 degree

### Main Upgrade Thesis

If we replace the ELP, the replacement should win mainly on:
- Better backlight / HDR performance
- Better exposure behavior on faces in doorway contrast
- Better live face detail under motion
- Better 24/7 reliability and thermal confidence
- Better interface / transport confidence than USB 2.0

### Current Serious Contenders

#### Arducam B0496 / B0496C / IMX462

Why it is on the list:
- Best current indoor dim-light value candidate for the exact ELP failure mode
- 2MP Sony IMX462 with 2.9 um pixels, USB 3 class transport, and uncompressed YUY2 path
- Listed 1920 x 1080 at 60 fps and 1280 x 720 at 80 fps over USB 3
- Listed 85 degree HFOV, F1.0 M12 lens, manual focus, and visible-light IR-cut configuration
- Official Arducam listing observed around USD 135.99 without enclosure in May 2026; B0496C is the enclosed variant and can price higher by seller

What to remember:
- Treat this as the first value test when the real problem is indoor darkness forcing long exposure, not primarily harsh outdoor backlight
- It should beat the ELP on usable shutter-speed brightness because IMX462 pixels have about 6.7x the area of IMX298 pixels before sensor-generation/ISP differences
- The tradeoff is only 2MP, so it may lose face-pixel margin near the full 3 m envelope compared with IMX678
- Do not confuse this with IMX662; the official B0496 datasheet says IMX462
- Best validation role: low-blur / low-noise / short-exposure reference against B0497C, not guaranteed final production pick

#### Arducam B0498 / IMX585

Why it is on the list:
- Current most plausible upgrade path from the ELP
- Better sensor class than IMX298
- USB 3 class transport
- Still module-like enough to fit a clean terminal design

What to remember:
- Strong candidate if the goal is a real image-quality jump without going to bulky CCTV hardware
- Lens quality matters; bad glass will waste the sensor advantage
- Needs real validation in this doorway, not just trust from sensor branding
- Current best overall image-first candidate if larger optics / module depth are acceptable
- Important packaging caveat: the commonly listed bundled 16mm lens is wrong for this doorway and would need to be replaced with a much wider lens, which increases bulk and mechanical risk for a clean terminal design

#### Arducam B0497C / IMX678

Why it is on the list:
- New serious shortlist candidate from the latest research pass
- STARVIS 2 class sensor with stronger HDR story than the ELP baseline
- More compact sensor format than IMX585, which may fit the terminal design better
- USB 3 class transport
- Official listing observed around USD 159.99 without enclosure in May 2026

What to remember:
- Strong candidate if terminal compactness, 80-90 degree framing, and 2-3 m face-pixel margin matter more than maximizing raw short-exposure brightness
- Likely the best compact all-around doorway upgrade over the ELP if the claims hold up
- Needs direct validation against B0496 / IMX462 in the actual doorway because smaller pixels may still lose on the darkest walking faces
- Arrival probe on Windows confirmed the practical SmartCampus profile: DirectShow/YUY2 `1920 x 1080 @ 60 fps` with Arducam ultra-low-light enabled through UVC backlight compensation `1`; `3840 x 2160 @ 15` and `1280 x 720 @ 90` also work, while `2560 x 1440 @ 30` is not exposed and falls back to 1080p.
- Low-light mode creates moving RGB/luma speckle that makes YOLO boxes visibly jitter. Raw PNG validation now uses detector-only temporal IIR (`alpha=0.15`), a stricter two-stage dark-speckle trigger (`3.5/2.5` hysteresis), `detector_max_side=800`, and display-only bbox smoothing (`beta=0.45`); FaceID/PAD/rendering stay on raw unsmeared frames, normal phone/Arducam-front clips stayed off, and raw noisy person/black captures triggered.
- Jetson doorway calibration on 2026-07-14 found manual exposure `150` a better motion/detail baseline than `400`, while the sensor's whole-frame auto mode darkened a close face against the bright room. The B0497 runtime therefore uses a lightweight face-priority controller: capture frames continuously maintain empty-scene exposure in idle preview and live runs, while current face boxes and then YOLO head regions preempt scene metering when available. The pilot profile makes a direct proportional correction in one command, meters the darkest valid subject when several people are present, and targets brighter faces because underexposure is more damaging here. Jetson updates are bounded to 10 Hz and written asynchronously. On the Orin Nano Super, `tools/benchmark_adaptive_exposure.py` measured about `1.02 ms` per 1080p two-face update (`~1.02%` of one CPU core at 10 Hz); this is exposure control, not multi-frame HDR.

#### e-con See3CAM_CU81 / AR0821 HDR

Why it is on the list:
- Strong industrial vendor candidate
- HDR-focused positioning
- Better deployment/support confidence than generic marketplace modules

What to remember:
- One of the best serious industrial options under active consideration
- More credible than ELP on reliability and support
- Still needs practical validation on actual face quality, not just HDR marketing

#### e-con RouteCAM_CU86 / IMX678 GigE

Why it is on the list:
- Strong hardened-deployment candidate
- IMX678 sensor with industrial GigE / PoE packaging
- Useful if cable distance, enclosure sealing, or deployment ruggedness become primary concerns

What to remember:
- Strong technical option, but not automatically the best fit for a clean compact terminal
- More of a special-case deployment option than the default recommendation
- Keep it on the shortlist for industrial installs, not as the first compact terminal buy
- Treat it as the best native-ruggedized option, but likely overbuilt for a handle-side compact terminal unless the final installation is more exposed than currently expected

#### Basler dart / IMX334

Why it is on the list:
- Reliability-first industrial option
- Strong machine-vision vendor
- Compact enough to still fit a clean terminal build

What to remember:
- Strong if long-term deployment confidence becomes as important as raw image gain
- May win on build quality more than on pure doorway HDR
- Keep as a watchlist / reliability alternative, not the current preferred HDR-first pick

#### IDS IMX678 industrial cameras

Why it is on the list:
- First serious industrial challenger that might beat Arducam on software stack, connector quality, and long-term support
- Worth checking if the project starts valuing industrial SDK/control maturity as much as raw compact-value

What to remember:
- Treat IDS as a watchlist challenger, not the new winner yet
- Recent research mixed XLS, LE, and SLE family references too loosely, so exact product-to-sensor mapping must be verified before promoting any IDS part into the main shortlist
- If a true compact IMX678 IDS option with the right mount, size, and purchase path is confirmed, it may become the strongest industrial alternative to Arducam

#### Vadzo Vajra-821CRS / AR0821

Why it is on the list:
- Premium HDR-oriented option
- Useful ceiling reference for harsh lighting

What to remember:
- Likely expensive overkill unless it clearly beats cheaper industrial options

#### Future IMX908 / STARVIS 3 class modules

Why it is on the list:
- Future watchlist for stronger HDR-focused sensors

What to remember:
- Track it, but do not block current decisions on future availability

### Deprioritized

#### Consumer webcams

Examples previously discussed:
- OBSBOT Meet 2
- Insta360 Link 2C
- Logitech MX Brio
- Insta360 Link 2C Pro

Why deprioritized:
- Consumer lifecycle
- Autofocus / thermal / serviceability concerns
- Less confidence for 24/7 multi-year terminal deployment

#### Bulky CCTV

Why deprioritized:
- Fights the clean terminal design goal

Exception:
- If one clearly outperforms module-style options while still fitting the industrial design, it can come back onto the list

### Lens / FOV Memory

- Target framing is around 80 to 90 degree HFOV unless testing proves we need more or less coverage.
- Low-distortion optics matter because the camera is side-mounted and people appear near frame edges.
- Manual focus is preferred over autofocus for a fixed doorway terminal.

### Price Memory

Keep prices with source/date confidence instead of treating them as exact:

- ELP-USB16MP01-BV100 baseline: about USD 60 from marketplace discussion; low-confidence retail baseline, but good enough for value comparison
- Arducam B0496 / IMX462: official Arducam listing observed around USD 135.99 without enclosure in May 2026; B0496C is the enclosed variant and can be higher by seller; medium confidence as sample-buy pricing
- Arducam B0497 / IMX678: official Arducam listing observed around USD 159.99 without enclosure in May 2026; medium confidence as sample-buy pricing
- Arducam B0498 / IMX585: observed around EUR 279 retail from reseller listings in late 2025 / early 2026; medium confidence as sample-buy pricing, not volume pricing
- Arducam B0497C / IMX678: observed around EUR 199 to EUR 221 retail from reseller listings in late 2025 / early 2026; medium confidence as sample-buy pricing
- e-con See3CAM_CU81 / AR0821: observed around USD 249 sample pricing with stronger vendor confidence than reseller-only prices
- e-con RouteCAM_CU86 / IMX678 GigE: observed around USD 379 sample pricing with stronger vendor confidence

Price rule:
- Record currency, observation date, and whether the number is vendor, distributor, reseller, or estimate
- Do not normalize EUR or other currencies into USD unless the conversion date is explicit
- Every camera recommendation should include the last observed price, source, date, and whether it includes enclosure/lens/cable; if price is missing or stale, say so instead of implying value confidence

### Value Judgment

- ELP-USB16MP01-BV100 is still the best cheap baseline because it is compact, manual/fixed focus, low power, and good enough to prove the doorway concept cheaply
- For a mostly indoor doorway where the ELP is acceptable except too dark at motion-safe exposure, Arducam B0496 / IMX462 is the best current value test because it prioritizes large pixels, F1.0 optics, USB3, and 1080p60 over megapixels
- Arducam B0497C / IMX678 is the best compact all-around upgrade for mixed indoor/backlit doorway use because it keeps more face-pixel margin at 2-3 m while still improving low-light/interface quality over IMX298
- Arducam B0498 / IMX585 is the image-first step-up, but not the best value first buy because the bundled lens is wrong for this doorway and the larger-sensor wide-lens path adds bulk and integration cost
- RouteCAM_CU86 is the ruggedized system option, not the best value compact-terminal option
- If buying one camera to answer the indoor dimness/motion-blur question, buy/test B0496 first; if buying one camera to cover indoor plus doorway backlight and distance margin, buy/test B0497C first

### Research Benchmark Score

This is a weighted desk-research score, not a hardware-measured final result.

Scoring weights:
- Backlight / HDR / usable face detail: 30%
- Terminal fit / compactness / correct FOV path: 20%
- Focus suitability for the 0–3 m doorway zone: 15%
- 24/7 deployment confidence / environmental fit: 15%
- Power / thermal fit for a compact terminal: 10%
- Price-to-value: 10%

Current research-based scores:

| Camera | Score | Why |
| --- | --- | --- |
| Arducam B0497C / IMX678 | 82% | Best overall balance of HDR potential, compact terminal fit, manual focus, power draw, and value |
| Arducam B0498 / IMX585 | 74% | Strongest image-first option, but loses points on lens mismatch, bulk, and lower value as a first buy |
| e-con See3CAM_CU81 / AR0821 | 68% | Strong compact industrial fallback, but less favored for this moving backlit use than the Starvis 2 path |
| e-con RouteCAM_CU86 / IMX678 | 64% | Strong ruggedized deployment option, but too bulky and overbuilt for the intended compact terminal unless exposure risk increases |
| ELP-USB16MP01-BV100 | 55% | Best cheap baseline, but held back by USB 2.0, generic ISP confidence, and weaker backlight/HDR trust |

How to read this:
- The score is for this exact handle-side doorway terminal, not general camera quality
- A lower score does not mean a camera is bad; it means it fits this job worse once cost, bulk, focus behavior, and deployment realities are included
- Hardware testing can and should override these scores if real doorway results disagree

### Repo-Specific Camera Memory

- The pipeline is face-size, blur, brightness, and liveness gated before AdaFace can help.
- A camera that looks fine to a human can still fail this pipeline if face crops are small, smeared, noisy, or backlit.
- Desktop native-camera preview reuses the live capture negotiation path, so preview behavior is meaningful for camera evaluation.
- Capture is config-driven through `CameraConfig`; prefer config changes over code changes when testing cameras.
- The current SmartCampus Windows profile for the 16MP ELP camera prefers `2320 x 1744` MJPG at `30 fps` before lower fallback modes.
- Keep the vendor listing mode table separate from the validated repo capture profile; the listing still says `2048 x 1536` MJPG `30 fps`, but the current tuned profile now tries `2320 x 1744` first because it was confirmed as the highest stable 30 FPS mode in the harness.

### Open Questions

- Which candidate gives the highest usable-face rate in the real backlit doorway?
- Does IMX585 beat IMX678 and AR0821 for this specific recognition-first pipeline, or are they just different tradeoffs?
- Which lens gives the right 80 degree-ish coverage on each shortlisted sensor without ugly distortion?
- Which candidate still looks like a clean terminal component after actual enclosure design?
- Is the jump from the roughly $60 ELP to a roughly $250+ industrial module justified by measured recognition improvement?
- Do we need a fully native-ruggedized camera, or is a compact module behind the terminal's own sealed window the better system design?
- Is there an exact IDS IMX678 product with the right size, mount, and purchase path that is genuinely better than Arducam for this terminal, or are the reports over-mixing IDS product families?

### Current Working Recommendation

- Best cheap baseline: ELP-USB16MP01-BV100 (80 degree)
- Best current overall upgrade candidate: IMX585 USB 3 class module
- Best compact/value serious upgrade candidate: IMX678 USB 3 class module
- Best industrial-support candidate: e-con See3CAM_CU81
- Best hardened deployment option if PoE / rugged install matters: e-con RouteCAM_CU86

### Current Best Decision

- Best current decision: buy/test Arducam B0497C / IMX678 first
- Why: it matches the doorway geometry best right now with the least mechanical penalty, the right default FOV class, low power draw, manual focus, and a realistic path to a clean terminal build behind the terminal's own sealed window
- Second buy only if needed: Arducam B0498 / IMX585
- Why second: it is still the image-first shadow-detail option, but the bundled lens is wrong for this doorway and the larger-sensor wide-lens path adds bulk and integration risk
- Do not make RouteCAM_CU86 the first buy for this product
- Why not: it is the best native-ruggedized option, but it is likely too bulky and overbuilt for the intended handle-side compact terminal unless the final installation is clearly more exposed than currently expected
- Keep See3CAM_CU81 as a fallback compact industrial option, not the lead recommendation
- Keep IDS IMX678 cameras on watchlist until an exact model/SKU with verified mount, dimensions, and purchase path is confirmed cleanly

### Two-Camera Deployment Strategy

- If each room has two cameras, it is reasonable to allocate the stronger camera to the harder doorway edge and the cheaper camera to the easier indoor-facing view
- Recommended split for now:
  - doorway / backlit / uneven-light / multi-person edge view -> Arducam B0497C / IMX678
  - indoor-facing / more even light / more cooperative face angle view -> ELP baseline if testing shows it is sufficient
- This is the best cost allocation if the indoor camera really is easier and does not need the same HDR margin
- Tradeoff: mixed cameras mean per-camera tuning may matter more, and the indoor camera may still need a different FOV or exposure profile

Current buy/test order:
- Buy/test first: Arducam B0497C / IMX678 if the goal is the best compact terminal-fit upgrade with strong HDR upside and lower cost than IMX585
- Buy/test second: Arducam B0498 / IMX585 if the IMX678 still leaves too much shadow noise or face loss in the hardest backlit frames
- Treat this as procurement priority, not final proof that IMX678 is universally better than IMX585

### Indoor Value Research Pass - May 2026

Current indoor-only framing:
- The ELP-USB16MP01-BV100 is not failing because resolution is too low; it is failing because the scene gets too dark at motion-safe shutter/exposure settings.
- For a mostly indoor terminal, prioritize short-exposure brightness, low noise, stable manual/fixed focus, 24/7 UVC behavior, and enough face pixels over rugged outdoor packaging or maximum HDR.
- The first bakeoff should compare B0496 / IMX462 against the existing ELP at fixed exposure settings before buying bulk or moving to larger/bulkier cameras.

Best current indoor value candidate:
- Arducam B0496 / B0496C, official listing: https://www.arducam.com/arducam-2mp-imx462-manual-focus-usb-3-0-camera-module.html
- Why: IMX462, 2.9 um pixels, F1.0 lens, USB 3.2 Gen 1, YUY2, 1080p60, 720p80, 85 degree HFOV, manual/fixed focus, Windows/Linux UVC controls.
- Price memory: Arducam official listing observed at about USD 135.99 without enclosure in May 2026; B0496C is the enclosure variant and seller listings can be closer to USD 180-190.
- Role: best value test for indoor dimness + motion blur; it is not automatically the best final camera if 3 m face-pixel margin matters.

How the previous USD 160-ish pick stacks up:
- Arducam B0497 / B0497C, official listing: https://www.arducam.com/product/arducam-8-3mp-imx678-manual-focus-usb-3-0-camera-module/
- Ordered outdoor/doorway test unit: Arducam B0497C enclosed IMX678 listing observed at USD 174.99 in May 2026: https://www.arducam.com/arducam-8-3mp-sony-starvis-2-imx678-ultra-low-light-manual-focus-usb-3-0-camera-module-with-enclosure.html
- Why it was selected before: IMX678 STARVIS 2, 8.3MP, USB3/YUY2, 1080p60, 720p90, 88 degree HFOV, better mixed doorway/backlight and 2-3 m face-size margin than 2MP modules.
- Indoor-only concern: IMX678 has 2.0 um pixels, so B0496 / IMX462 has the stronger pure low-light photon budget at the same shutter time.
- Decision rule: B0497 is the better one-camera all-around doorway pick; B0496 is the better value pick if the problem is simply indoor darkness causing exposure-driven blur.
- Local test note, May 2026: the ordered B0497C / IMX678 performed very well in real testing, including very low light, and appears to switch into a bright low-light mode; treat it as a proven strong reference camera rather than only a paper contender.

Cheap near-ELP-price alternatives found:
- ELP-USB1080P03-F1L4 / SmartSens SC2210, vendor page: https://www.webcamerausb.com/elp-starvis-low-light-camera-module-00001lux-h264-30fps-1080p-usb-camera-100db-snr-for-uavsvehicles-p-554.html
- Why it matters: about USD 62.37, 2MP, 1/1.8 inch SC2210, 4.0 um pixels, F1.0 lens, low power, 38 x 38 mm board, optional FOV/lens paths.
- Risk: USB2, 1080p YUY2 only 5 fps, practical 1080p path is MJPEG/H.264 at 30 fps, generic low-cost ISP/listing confidence; it may be a cheap brightness experiment, not a trusted production pick yet.
- Spinel UC20MPI / IMX327, vendor page: https://www.spinelelectronics.com/product/uc20mpi/
- Why it matters: about USD 58-64, Sony IMX327, 2.9 um pixels, manual focus, 2MP 1080p, UVC, low power, selectable M12 lenses.
- Risk: USB2 and 1080p YUY2 only 5 fps / 720p YUY2 10 fps, so the real path is MJPEG 30 fps; older STARVIS generation than IMX462/IMX662.

Industrial / support alternatives:
- e-con See3CAM_CU27 / IMX462: strong USB3 industrial-support version of the 2.9 um low-light path, with 1080p60 UYVY and 1080p100 MJPEG, but the default 102.69 degree HFOV is wider than ideal for recognition-first doorway use.
- e-con e-CAM212_USB / IMX662: compact IP55 USB2 IMX662 option with HDR and 2.9 um pixels, but 1080p30 compressed formats and very wide 140.5 degree HFOV make it less clean for this terminal without customization.

Current indoor bakeoff recommendation:
- Minimum spend test: existing ELP vs ELP SC2210 or Spinel IMX327 if the goal is to stay near USD 60 and accept risk.
- Best value serious test: existing ELP vs Arducam B0496 / IMX462.
- Best all-around doorway comparison: add Arducam B0497 / IMX678 beside B0496 to decide whether 2MP low-light or 8MP distance margin wins in the real doorway.
- Test with fixed exposure first, not auto exposure: if a camera only looks good by dropping shutter to motion-blur territory, it fails this job even if the preview looks bright.

### Indoor Replacement Report - May 2026

Source report:
- `D:/Download/Indoor Camera Replacement Research for SmartCampus Face Recognition.pdf`

Durable conclusions:
- Best serious indoor value remains Arducam B0496 / B0496C IMX462, not the outdoor/reference B0497C, because it is the cheapest complete product found with IMX462 2.9 um pixels, F1.0 lens, about 85 degree HFOV, M12 manual focus, USB3/UVC, and real 1080p60 plus 720p80 YUY2.
- The report observed B0496 board-only around USD 143.99 on Arducam official in May 2026; use board-only plus a simple project enclosure if indoor value matters more than seller-bundled casing.
- Best near-USD-60 experiment is Arducam B0576 / B0576C IMX662, but only as a screening test because the off-the-shelf unit is fixed focus from 3 m to infinity and practical 1080p is MJPG/H.264 at 30 fps with YUV only at small AI-oriented resolutions.
- B0588 / IMX662 is a strong USB3 alternative but weaker value than B0496 for this deployment because seller snapshots put it near USD 148, suggest compressed high-rate modes, and show 3 m-infinity fixed-focus behavior.
- See3CAM_CU27 / IMX462 is the best industrial-support option under the indoor ceiling, with UYVY 1080p60, but the stock 102.69 degree HFOV wastes face pixels versus the 80-90 degree target unless a lens/customization path is accepted.
- USB3 and uncompressed YUY2/UYVY are image-quality budget for this pipeline: compressed 1080p30 and slow YUY2 modes can look bright in preview but still feed smeared/blocky crops to SCRFD, PAD, and AdaFace.
- With 1920 horizontal pixels and 85 degree HFOV, a 16 cm face is roughly 335 px wide at 0.5 m, 168 px at 1 m, 84 px at 2 m, and 56 px at 3 m; 2MP is comfortable to about 2 m and starts getting marginal near 3 m.
- Visible fill light should be tested with the camera upgrade, not used as a reason to stay on the current IMX298 ELP; NIR needs explicit SCRFD/PAD/AdaFace validation before relying on it.

Report ranking to remember:
- 87: Arducam B0496 / B0496C IMX462 - best serious indoor value and best under-USD-150 pick
- 79: Arducam B0588 IMX662 - strong USB3 alternative, but focus/compression tradeoffs
- 78: e-con See3CAM_CU27 IMX462 - best industrial-support option, but stock FOV too wide
- 75: Spinel UC20MPJ IMX462 - cheaper manual-focus IMX462 board, but USB2 and slow YUY2
- 73: Arducam B0576 / B0576C IMX662 - best near-USD-60 screening experiment
- 71: Waveshare SC2210 - cheap large-pixel runner-up, but weak practical transport path
- 69: ELP SC2210 - plausible optical fix but likely compression false economy
- 68: Spinel UC20MPI IMX327 - cheap manual-focus older STARVIS option with slow YUY2

Deep-research prompt rule:
- For indoor camera procurement prompts, lead with the real failure mode and value decision, then provide known research as starting context; ask the researcher to find better complete products rather than re-evaluate only the named candidates or produce a test plan.

### Indoor Procurement Report - May 2026

Source report:
- `D:/Download/SmartCampus Indoor Camera Procurement Research.pdf`

Durable conclusions:
- B0496 / IMX462 still stands as the best serious indoor value after broader procurement research; official Arducam listings on 2026-05-07 showed USD 135.99 to USD 143.99 for the base product.
- The report's useful new cheaper spoiler is ELP-SUSB1080P01-L29 / IMX291 USB3 at USD 60.90 from ELP/WebCameraUSB in May 2026: USB3, YUY2 1080p50, 2.9 um pixels, M12 lens path, and exposure/gain controls.
- Treat ELP-SUSB1080P01-L29 as the cheapest technically credible gamble, not the serious recommendation: the page says 2.9 mm fixed-focus interchangeable M12 lens, cable included, adjustable exposure/gain, USB3, and 1080p50 YUY2, but does not clearly publish HFOV or F-number and has lower complete-product/support confidence than B0496.
- Do not confuse ELP-SUSB1080P01-L29 / IMX291 USB3 with Arducam's IMX291 low-light USB2 webcam boards; same Sony sensor does not mean same product, and Arducam's 100 degree IMX291 page reports USB2 with YUY2 only 1080p5 / 720p10, making it a poor fit for the indoor motion-blur problem.
- e-con See3CAM_CU27 / IMX462 looked attractive at USD 89 sample pricing with USB3.1 and UYVY 1080p60, but loses as a complete indoor product because stock optics are F2.8, 102.69 degree HFOV, and fixed focus; compared with B0496 F1.0, it gives away too much light and face-pixel density unless re-lensed.
- B0496's 2.9 um / F1.0 stack has roughly 5.7x the native per-pixel exposure-headroom proxy of B0497C's 2.0 um / F1.65 stack, so B0497C remains the better general/reference camera but not the more indoor-targeted blur fix.

Procurement ranking to remember:
- 87.5: B0496 / IMX462, USD 135.99-143.99 - best serious indoor value
- 73.5: ELP-SUSB1080P01-L29 / IMX291 USB3, USD 60.90 - best cheap technically credible gamble
- 71.0: B0497C / IMX678, USD 159.99-174.99 - excellent reference/general camera, not the indoor value winner
- 70.8: B0588 / IMX662, USD 139.99-147.99 - too close to B0496 while giving up too much on high-rate uncompressed path/focus confidence
- 69.8: ELP SC2210, USD 62.37 - brightness-first bargain but USB2 transport makes the practical path weak

ELP newer/adjacent product check:
- ELP's USB3.0 camera category in May 2026 mostly lists variants of the same IMX291 USB3 1080p50/YUY2 core with different lenses, not a newer low-light sensor that obviously beats the SUSB1080P01 family.
- Notable same-core variants: LC1100/no-distortion lens at USD 60.90, L80/8mm lens at USD 58.80, MFV(2.8-12)/CS varifocal at USD 72.40, and 170 degree/fisheye variants around USD 63; choose lens/FOV fit over assuming a different SKU is newer.
- ELP global-shutter 5MP OX05B1S options around USD 150 exist and help motion geometry, but they are not the indoor value default because price approaches B0496/B0497 territory and the low-light/face-ID value is less clear than the IMX291/B0496 path.

ELP vendor reply:
- Judy from Shenzhen Ailipu / ELP replied on 2026-05-12 that L29 HFOV is about 116 degrees with F2.2 aperture, LC1100 HFOV is about 68 degrees with F2.4 aperture, both default focus ranges are 1-3 m, and both M12 lenses are manually adjustable.
- ELP recommended LC1100 for 0.5-3 m because it is no-distortion, but its 68 degree HFOV is narrower than the current 80 degree indoor framing and F2.4 is much slower than B0496's F1.0.
- This reduces the cheap ELP IMX291 value case for the exact low-light blur problem: the sensor/USB3 path is good, but the stock lenses give away about 4.8x (F2.2 L29) to 5.8x (F2.4 LC1100) lens light versus an F1.0 B0496-style lens.
- AliExpress ELP USB Camera Global Vision listing captured on 2026-05-14 shows the same IMX291 USB3 1080p50/YUY2 product family at USD 58.52-60.61 plus shipping, with lens options including L36 (FOV 90), L29 (FOV 110), L28 (FOV 105), L60 (FOV 55), LC1100 (FOV 65-70), H100 (FOV 95-100), and H120 (FOV 120-125).
- For the cheap ELP indoor gamble, L36 (FOV 90) is the best listed lens option by framing because it is closest to the current 80 degree target; remaining unknown is L36 aperture / F-number, since Judy only confirmed F-number for L29 and LC1100.

### Arducam Noise Probe

- `tools/probe_camera_noise.py` benchmarks low-light RGB speckle using the static `Liveness test/arducam noise.mkv` fixture plus a clean-video guardrail. The runtime integration is intentionally conditional and Arducam-profile scoped: trigger on dark-region chroma speckle, then smooth only Cr/Cb in dark regions while preserving original luma to avoid the detail loss seen in whole-frame downsample filters.
- Current local evidence: the runtime dark-chroma filter keeps clean-video denoise off, drops noisy-clip chroma speckle from roughly `9.7 -> 0.2-0.9`, and avoids the ~55% clean-frame detail loss caused by the earlier full-frame downsample/IIR prototype. It still needs live person/YOLO validation before treating it as a tracking fix.
- Very-dark luma smoothing was reverted because it created face/hair halos. Torch CUDA denoise support exists as an option, but local RTX 4060 upload/download timing was slower than the optimized CPU path for the current 1080p frame flow, so the Arducam profile keeps `low_light_denoise_use_gpu=false`.
- `tools/benchmark_camera_denoise_runtime.py` is the CPU-vs-Torch-CUDA harness for this denoiser. A May 2026 run showed CUDA was faster by roughly `0.5-1.9ms` active, but differed from CPU output much more on the low-light person clip (`CPUd ~7.65`) and forced-on clean clip (`CPUd ~1.88`), so keep CPU default until the CUDA color path is visually validated.

### Update Rule

When camera research changes, update this file with:
- new contender added or removed
- corrected specs
- new strengths / weaknesses
- price shifts that change value judgment
- any real test result that changes ranking
