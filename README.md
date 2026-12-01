# MAP-GRHE — local demo system

Local-only, four-service demo of the dual-private, homomorphically
encrypted iris verification system. Runs the full research
pipeline from a live camera capture through to a certified
ACCEPT / REJECT / UNCERTAIN, and makes the two novel mechanisms
visible while they happen.

Everything runs on one machine. Every published port is bound to
`127.0.0.1`. The page loads no external script, style or font.

```
frontend (nginx + React, 127.0.0.1:3000)
    │  talks only to client-agent
    ▼
client-agent (FastAPI, 127.0.0.1:8002)
    │  the only service that ever touches a raw image
    │  or a plaintext descriptor
    ▼
matcher (127.0.0.1:8000)      ciphertext only, no secret key
    ▼
decision (127.0.0.1:8001)     the only holder of the secret key
```

---

## 1. Prerequisites

Docker Desktop with Compose v2, and roughly:

| resource | needed |
|---|---|
| disk | ~1.0 GB artifacts + ~4 GB images |
| RAM for `client-agent` | ~3 GB (Torch + up to 10 public contexts) |

Give Docker at least 6 GB of RAM.

---

## 2. One-time setup

### 2a. Install the ArcIris extractor  **(required)**

The pipeline's embeddings come from ArcIris ResNet100, and the
frozen decision threshold `0.7453157901763916` is calibrated to
*those* embeddings. `client-agent` will not substitute a different
feature extractor: without these two files it reports
`status: degraded` and returns `503` on enroll/verify rather than
producing decisions that look certified but mean nothing.

```bash
python scripts/fetch_arciris.py
```

That fetches both pieces with no manual step:

- the ArcIris modules from the upstream GitHub repo, and
- `ResNet100_154000.pt` (344,084,999 bytes, sha256
  `466014be7723eb0b1a741dcff5a0c8ae51d1918818a6b021952f9c4ccd443f8f`)
  from the public Notre Dame Box folder named in that repo's
  `methods/ArcIris/Python/models/readme.txt`.

The download streams to a `.part` file and is renamed only after
the byte count matches, so an interrupted transfer can never be
mistaken for a good checkpoint. If you already have the file:

```bash
python scripts/fetch_arciris.py --weights /path/to/ResNet100_154000.pt
```

Check what is installed at any time:

```bash
python scripts/fetch_arciris.py --check
```

### 2b. Generate the low precision rungs

`artifacts/` ships with contexts for scales 4096, 8192 and 16384.
The precision ladder also uses 512, 1024 and 2048, which are
generated from the notebook's own construction:

```bash
docker compose run --rm profilegen
```

This first re-derives the three profiles already in the manifest
and refuses to continue unless it reproduces every recorded CRT
prime and capacity figure exactly — so the new rungs are built by
provably the same construction, not a re-guess. Takes a few
minutes and adds ~330 MB.

Verify only, without generating:

```bash
docker compose run --rm profilegen python scripts/generate_profiles.py --verify
```

---

## 3. Run

```bash
docker compose up --build
```

Then open **http://127.0.0.1:3000**.

API docs for `client-agent` are at
**http://127.0.0.1:8002/docs**.

---

## 4. The two novel mechanisms, on screen

**Stage 5 — relational graph.** 32 nodes, one per angular sector,
each a 512-dim ArcIris descriptor, plus the circular relations
between neighbours. Node size and brightness are driven by the
real pre-normalization magnitude of each sector; edge thickness by
the real magnitude of each neighbour difference.

**Stage 6 — adaptive precision.** The system evaluates the
comparison at the lowest candidate precision first and escalates
only if the max-over-shifts decision did not certify. Each rung
shows its real data-dependent error bound and the real verdict
that rung produced.

---

## 5. What is stored, and where

| location | contents | secret? |
|---|---|---|
| `artifacts/public/` | public CRT-BFV contexts | no |
| `artifacts/private/` | **secret** CRT-BFV contexts | **yes** |
| `artifacts/store/templates.json` | enrolled templates, Base64 ciphertext | no (undecryptable without the secret key) |
| `state/enrollments.json` | per-user quantized L1 magnitudes + timestamps | no descriptors |
| `models/` | ArcIris code and weights | no |

`state/enrollments.json` holds, per user and per scale, two
integers: `sum|rint(nodes × scale)|` and `sum|rint(edges × scale)|`.
The verifier needs them to compute the exact pair error bound,
because the enrolled descriptors exist only as ciphertext on the
matcher. They are aggregate magnitudes over 32×512 signed values
with no positional information, so they cannot reconstruct the
graph, the strip or the iris.

Raw images and plaintext graphs exist only inside `client-agent`,
only for the duration of one request, and are never written to
disk or logged. The `encrypted` event carries
`discard_confirmed: true` once they are gone.

> **Security note.** `artifacts/private/` contains real secret key
> material and this project sits under a OneDrive-synced Desktop
> folder, so those keys are being synced to the cloud. For filing
> work, move `artifacts/` somewhere outside OneDrive and point the
> compose volumes at it.

---

## 6. Keys

Three separate keys, in `.env`:

- `MATCHER_API_KEY`, `DECISION_API_KEY` — internal. Attached by
  `client-agent` server-side. A caller of `client-agent` never
  receives them.
- `CLIENT_API_KEY` — the outer, public-facing key. nginx attaches
  it as `X-Client-API-Key` when proxying, so the browser never
  holds any key either.

---

## 5a. Capturing from a webcam — what to expect

The capture stage takes either kind of input, declared by the
caller as `input_kind`:

- `eye` — the image is already an eye or iris crop (an
  IITD-style 320×240 frame). Used as-is.
- `face` — a camera frame containing a face. **YuNet**
  (`cv2.FaceDetectorYN`) locates the face and returns five
  landmarks including both eye centres. A 4:3 window sized from
  the interocular distance is cropped around **each** eye and
  resampled to 320×240; both are carried through the pipeline
  independently (see "Both eyes, kept apart" below).

Sizing the crop from the interocular distance rather than from a
face box is what makes this work at any camera distance: an iris
spans roughly 0.22 of that distance, so a window of
`MAP_GRHE_EYE_CROP_SCALE` (default 0.5) × that distance always
lands the iris at roughly 70px radius, inside the 45–120px band
`segment_iris_v2` searches.

**Resolution matters less than it looks.** It is tempting to
assume a webcam iris is simply too small to match — the iris is
only about 0.22 × the interocular distance across, so at arm's
length it is 20–30 px wide against the 100 px+ ISO/IEC 19794-6
asks for. That assumption is wrong here, and it was measured
rather than argued. Downsampling IITD irises to a given real
diameter, re-upsampling, and matching genuine pairs:

| iris px | genuine mean | accepted |
|---|---|---|
| full | 0.8759 | 6/8 |
| 100 | 0.9063 | 8/8 |
| 60 | 0.8589 | 7/8 |
| 46 | 0.8825 | 7/8 |
| 38 | 0.8505 | 7/8 |

At a 38 px iris, genuine pairs still score 0.85 against a 0.745
threshold. Resolution alone does not explain a failed webcam
verification; illumination and segmentation dominate. Reproduce
with `scripts/validate_pipeline.py`.

The quality gates below are still worth having — more pixels are
never worse, and the gates catch genuinely unusable frames — but
do not read a `too_far` rejection as the reason a match failed.

The capture stage:

- rejects anything under `MAP_GRHE_MIN_INTEROCULAR` (default
  140px between the eyes) as `too_far`, naming the measured
  distance and the resulting iris size;
- reports `iris_diameter_px` and `iris_diameter_ok` on every
  accepted capture, so a thin capture is visible rather than
  silently matched;
- rejects out-of-focus crops on Laplacian variance, which also
  catches an upscaled image pretending to be a close-up.

For reliable matching, fill the frame with your face, or use the
`eye` path with a proper iris capture. The IITD images the
threshold was calibrated on are near-infrared close-ups, not
webcam frames.

### Both eyes, kept apart

A face has two irises, and they are **independent biometrics**.
Measured on IITD with this pipeline:

| | same eye, two captures | left vs right, same person |
|---|---|---|
| subject 014 | 0.7520 ACCEPT | 0.7239 REJECT |
| subject 016 | 0.7616 ACCEPT | 0.7298 REJECT |

A person's own two eyes score like two strangers. So an eye may
never be compared with the other eye — doing so rejects a genuine
user every time.

Accordingly, from a `face` capture the system extracts **both**
eyes, labelled `right` and `left` from YuNet's anatomical
landmark order, and:

- **enrolls both**, each under its own label, at every scale;
- **verifies both**, running the full precision ladder per eye
  against that same eye's template;
- **never cross-matches**. If the capture and the enrollment have
  no eye in common the request fails with `409
  no_comparable_eye` rather than comparing unlike things.

An `eye` capture is labelled `single`: which physical eye an
IITD-style crop shows cannot be known from the image, so it is
not guessed, and it is comparable only with a `single`
enrollment.

**Fusion.** Only verdicts can be combined, never scores — the
decision service discloses a verdict and nothing else, by
design. `MAP_GRHE_FUSION_RULE` selects the rule:

- `all` (default) — certified only when every eye compared
  agrees. Disagreement is reported as UNCERTAIN rather than
  broken by picking a side. Two independent biometrics agreeing
  is far stronger evidence than either alone.
- `any` — certified ACCEPT if any single eye certifies. Easier
  on the user, correspondingly weaker.

That trade-off is a policy decision, not a technical one, which
is why it is configuration rather than a hard-coded choice.

Enrollment is all-or-nothing across every eye and scale: a
failure partway rolls back everything it wrote, so a user is
never left half-enrolled and unverifiable.

### Two segmentation paths

`segment_iris_v2` was tuned on IITD **near-infrared** captures,
where the pupil is almost black against a brightly textured
iris. A visible-light webcam frame of a dark brown iris has
almost no pupil/iris contrast and plenty of competing dark
regions — lashes, brow shadow, the inner canthus — so its
dark-blob contour search mislocks, producing a garbage
descriptor and a confident but meaningless verdict.

So the two input kinds segment differently:

| input_kind | segmentation |
|---|---|
| `eye` | `segment_iris_v2`, exactly as validated |
| `face` | `segmentation_prior.py`, prior-constrained |

The face path has a geometric prior the IITD path does not.
Because the crop is sized from the interocular distance, the
iris always lands at about **70 px radius in the centre of the
320×240 crop, independent of camera distance**. So instead of
searching the whole frame, it searches a small neighbourhood of
a known answer using a Daugman-style integro-differential
operator — the boundary is where mean intensity around a circle
changes fastest with radius. That keys on the iris/sclera step
rather than absolute darkness, which is why it survives a dark
iris in visible light. The limbus is measured only on the
lateral arcs, since the eyelids occlude top and bottom.

Both boundaries must clear a minimum measured edge strength;
below it the capture is rejected with a specific reason rather
than segmented wrongly. `segment_iris_v2` itself is unmodified.

**Which one runs is decided per crop, not per input kind.**
`segment_iris_v2` is tried first and kept whenever its answer is
geometrically plausible — iris centre within
`MAP_GRHE_V2_CENTRE_TOL` of the expected centre, radius within
`MAP_GRHE_V2_RADIUS_TOL`, and an iris/pupil radius ratio inside
the physiological 1.5–5.0. Only when it fails those does the
prior-constrained search take over.

That ordering was measured, not assumed. Running all three on
byte-identical reframed IITD crops, 10 genuine pairs
(ground-truth iris radius 70.4 px):

| segmentation | genuine mean | accepted | mean iris r |
|---|---|---|---|
| `segment_iris_v2` alone | 0.8500 | 7/10 | 74.3 |
| prior-constrained alone | 0.8343 | 6/10 | 58.1 |
| **chooser (shipped)** | **0.8852** | **8/10** | **68.5** |

The prior-constrained operator systematically undershoots both
radii (iris −22%, pupil −33% against v2), and a shifted annulus
costs genuine matches — so it must not be the default. But it
rescues exactly the case it was written for, a visible-light
frame where v2 locks onto a lash or brow shadow, and the
combination beats either alone.

The `segmented` event carries the `method` actually used, the
expected vs found radius, and — when the fallback fired — the
`fallback_reason`, so a mislock is visible in the UI rather than
silently poisoning the verdict.

> OpenCV 5 removed the legacy `cv2.CascadeClassifier` API
> entirely, so Haar cascades are only a fallback for OpenCV 4
> builds. YuNet is the primary detector and is fetched by
> `scripts/fetch_arciris.py`. `GET /api/v1/health` reports which
> detector is actually available under `detector`.

## 6a. Measured behaviour on real IITD irises

Enrolling IITD subject 001 (left eye) and verifying against it,
on an 8 GB Docker VM with no GPU:

| step | time | notes |
|---|---|---|
| face/eye crop | 4–56 ms | |
| segmentation | 16–127 ms | |
| normalization | 1–9 ms | |
| ArcIris graph | ~410 ms | 64 s on the very first call |
| encryption, all 5 scales | ~560 ms | 80 ciphertexts, 34.6 MB |
| enroll, end to end | ~29 s | 3 min on the very first call |
| verify, end to end | 15–22 s | |

The first call used to pay for the 344 MB checkpoint load and
ten context deserializations. `client_agent/warmup.py` now does
both on a background thread at startup, and `GET /api/v1/health`
reports `warmup` progress while it happens.

The precision ladder behaved exactly as claimed:

| comparison | verdict | precision | escalated |
|---|---|---|---|
| 001 sample 02 vs enrolled 001 | ACCEPT, certified | **512** | no |
| 002 sample 01 vs enrolled 001 | REJECT, certified | **1024** | **yes** |

The genuine match certified at the cheapest rung. The impostor
comparison sat closer to the threshold, returned UNCERTAIN at
512 (bound ±0.0348) and escalated to 1024 (bound ±0.0173),
where it certified — bracketing the safety ratio in (1, 2.0138].

## 6b. Validating the port against the frozen calibration

The IITD database that the threshold was calibrated on can be
replayed through the ported modules:

```bash
IITD_ROOT="/path/to/IITD Database" docker compose run --rm validator
```

This runs `segment_iris_v2` → `normalize_iris` →
`extract_iris_graph` → `compute_relational_edges` over genuine
and impostor pairs and reports the score distributions against
the frozen threshold, plus the empirical EER.

Only the original 320×240 captures are used. The database also
ships a pre-normalized 432×48 set which the research pipeline
did not use; the validator skips it exactly as notebook cell 2
does (`if (w, h) == (320, 240)`). The header scan finds 2240
originals and 1120 pre-normalized, and 2240 is exactly the count
notebook cell 2 asserts (`len(df) == 2240`).

Measured over 30 identities, 90 graphs, 0 segmentation failures:

| | n | mean | sd | min | max |
|---|---|---|---|---|---|
| genuine | 90 | 0.841057 | 0.078365 | 0.720362 | 0.980548 |
| impostor | 400 | 0.731650 | 0.014660 | 0.683754 | 0.768155 |

| | |
|---|---|
| empirical EER | 12.11% |
| empirical EER threshold | 0.748475 |
| frozen threshold | 0.745316 |
| **difference** | **0.003159** |

**This is the port-fidelity evidence.** The operating threshold
re-derived independently from the ported modules lands within
0.0032 of the frozen value. Had `segment_iris_v2`,
`normalize_iris`, `extract_iris_graph` or
`compute_relational_edges` drifted during the port, the score
geometry would have moved and the frozen threshold would no
longer sit on the crossover.

The 12.11% EER on this subset is consistent with the notebook's
own reported RARGM figure of 10.37% (cells 44 and 87, against an
11.28% flat-descriptor baseline); 90 genuine pairs is a small
sample, so the two agree within sampling noise.

That EER also means the distributions genuinely overlap: 90% of
genuine pairs and 17% of impostor pairs sit above the raw
threshold. That is a property of the matcher, not of the port,
and it is precisely why certification matters here — a
comparison that falls inside the error band comes back
**UNCERTAIN** rather than as a confident wrong answer. Read the
verdicts, not the raw scores.

## 7. Acceptance checks

| check | how |
|---|---|
| fresh `docker compose up` brings up all four services | health strip goes green |
| two enrollments both appear | enroll two IDs, `GET /api/v1/users` |
| correct person → certified ACCEPT | verify a user against their own enrollment |
| different person → certified REJECT | verify against a different enrolled ID |
| borderline pair → honest UNCERTAIN | two near-duplicate sample images |
| trust checklist all pass, replay shows real 409 | stage 11, "Run replay test" |
| restart preserves enrollments | `docker compose restart`, list users |
| no `score` / `best_shift` in any response | browser dev tools, Network tab |

Most of that table is covered by an automated acceptance test
that drives the whole ciphertext path with synthetic graphs, so
it needs no camera and no ArcIris weights:

```bash
docker compose run --rm tester
```

It enrolls two users, matches a genuine / impostor / deliberately
borderline query, and asserts the verdicts are ACCEPT / REJECT /
UNCERTAIN, that no matcher response carries a `score` or
`best_shift`, that the decision service returns exactly its four
allowed fields, that a replayed nonce gets a real 409, and that
delete returns 204 then 404.

The synthetic graphs are L2-normalized per node exactly as
`extract_iris_graph` normalizes real descriptors — the frozen
threshold is only meaningful against that geometry. The
borderline case is built by binary-searching a blend coefficient
until the plaintext score sits on the threshold, so the UNCERTAIN
verdict is genuinely earned rather than asserted.

The certification unit test also still runs:

```bash
docker compose run --rm tester python test_certification.py
```

---

## 8. Known deviations from the original build brief

Three places where the brief could not be met literally. Each is
a deliberate choice with the reasoning recorded here.

**1. `safety_ratio` is returned as a certified interval, not an
exact number.** The exact safety ratio is
`|max_score − threshold| / error_bound`. Publishing it, together
with the threshold and bound that are already public, lets any
caller solve for the plaintext score — the one thing the decision
service exists to withhold. What is returned instead is what the
escalation genuinely proves:
`safety_ratio_lower_bound` and `safety_ratio_upper_bound`. A
certified verdict at bound *b* proves ratio > 1; if the previous
coarser rung with bound *b_prev* failed to certify, that also
proves ratio ≤ *b_prev / b*.

**2. `server_matching` reports one timing per match call, not one
per sector.** `dual_private_server_match` loops the four sectors
internally and returns a single aggregate `server_time`. Splitting
that total into four per-sector numbers would be exactly the
invented value the brief forbids, and exposing real per-sector
timings would mean modifying the matcher's matching logic, which
the brief also forbids. The panel therefore shows the real
per-call figure and says so.

**3. Precision is selected by real escalation, not by an a-priori
prediction.** The brief's event order implies precision is chosen
before encryption. But the certification test needs the score,
which is encrypted, so no honest a-priori choice exists. The
notebook's own validated `adaptive_dual_private_verify` resolves
this by escalating for real, and this system does the same:
`precision_probe` → `encrypted` → `server_matching` →
`precision_probe_result` per rung, then `precision_selected` with
the full candidate list. Every bound and verdict on the ladder is
measured, not predicted.

Two smaller notes:

- **Enrollment covers every candidate scale.** A query can only be
  matched against a template encrypted at the same precision, so
  the ladder the verifier may escalate through must all be
  enrolled up front. Enrollment therefore produces 16 ciphertexts
  per scale rather than 16 in total.
- **`input_kind` is explicit.** An IITD-style sample is already an
  eye crop and has no face to detect, so the caller declares
  `face` or `eye` rather than the server guessing.
