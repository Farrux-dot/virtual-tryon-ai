# AI Virtual Try-On Model Evaluation Plan

## Purpose and decision gate

Select the most viable AI virtual try-on approach before consumer application implementation begins. This document plans evaluation only: it does not authorize model installation, GPU rental, frontend selection, or feature development.

Initial candidates:

- CatVTON
- IDM-VTON
- OOTDiffusion

The evaluation must yield a recommendation, a reproducible evidence package, and an explicit go/no-go decision. A separate approval is required before integration or consumer-app work.

## Evaluation question

Which candidate produces realistic, consistent virtual try-on photographs while preserving the person's identity, garment design, and plausible body proportions across representative garments and source photographs at a usable operating speed?

## Eight criteria and provisional targets

Targets are acceptance thresholds for the 30-case pilot, not claims that a model has met them. Human scores use 1–5: 1 = unacceptable, 3 = usable with noticeable defects, and 5 = production-quality. Use at least two independent reviewers where practical.

| # | Criterion | What is assessed | Provisional pilot target |
|---|---|---|---|
| 1 | Identity preservation | Face, skin tone, hair, and distinctive non-clothing traits stay recognizably the same. | Mean >= 4.0/5; severe identity change in <= 5% of outputs. |
| 2 | Clothing-design preservation | Garment type, color, pattern, logos/text where applicable, structure, and key details are correct. | Mean >= 4.0/5; zero critical garment substitutions. |
| 3 | Body-proportion realism | Fit and body geometry are plausible; no conspicuous limb, torso, or scale distortion. | Mean >= 3.8/5; severe distortion in <= 10%. |
| 4 | Photographic realism | Lighting, edges, texture, occlusion, shadows, and artifacts produce a coherent photograph. | Mean >= 3.8/5; obvious artifacts in <= 15%. |
| 5 | Clothing-category handling | Quality works across the defined category mix, not only easy garments. | Every category mean >= 3.5/5; none trails overall by > 0.6. |
| 6 | Customer-photo robustness | Results withstand source-photo variation without systematic failure. | Every photo segment mean >= 3.5/5; technical completion >= 95%. |
| 7 | Speed | Prepared input to saved image, excluding queue time; measure p50 and p95. | 24 GB cloud: p50 <= 30 seconds and p95 <= 90 seconds/image. |
| 8 | Consistency / repeatability | Repeated seeds retain identity, design, and a usable composition. | Average score spread <= 0.75; materially inconsistent outputs <= 10%. |

## Fair 30-case pilot

### Frozen case manifest

Before scoring, freeze a numbered manifest of 30 consented customer-photo/garment pairs. Use the same source photo, garment reference, target resolution, preprocessing policy, and output count for every candidate wherever technically supported.

| Clothing category | Cases | Intended coverage |
|---|---:|---|
| Tops | 6 | T-shirts, shirts, blouses, light layers; varied colors/patterns. |
| Bottoms | 6 | Jeans, trousers, skirts; lower-body alignment and occlusion. |
| Dresses / one-piece | 6 | Short and long silhouettes; full-body drape. |
| Outerwear | 6 | Jackets, coats, hoodies; layers and sleeves. |
| Challenging / special construction | 6 | Knitwear, loose garments, asymmetry, moderate pattern complexity. |

Balance customer photographs across body proportions and the presentation/skin-tone range appropriate to the consented dataset; front and slight-angle poses; varied lighting; simple and moderately cluttered backgrounds; and close, medium, and full-body framing. Segment tags are for detecting uneven performance only—not proxies for protected traits.

### Repeat seeds and fair controls

For each candidate and all 30 cases, generate three fixed recorded seeds (A, B, C): 90 outputs per candidate and 270 initial outputs across the three candidates, before reruns for recoverable technical failures.

- If a candidate does not accept a seed, record the limitation and run its fixed configuration three times.
- Do not cherry-pick the best seed; score every completed planned output.
- Keep model failures distinct from infrastructure failures, but retain both.
- Use candidate-appropriate documented setup while keeping input assets, resolution, output count, and quality settings as comparable as possible.
- Record model release/checkpoint, code revision, dependency environment, GPU type/VRAM, driver/runtime, configuration, preprocessing, seed, timestamps, latency, and failure reason.
- Use a small non-scored smoke check to resolve invalid inputs or incompatible settings; do not change the manifest once scoring starts.
- Randomize and anonymize model outputs to reviewers where operationally possible.

## Scoring and reporting

1. Give reviewers the customer photo, garment reference, generated result, and rubric.
2. Have at least two reviewers independently score criteria 1–5 and 8; save initial ratings before reconciliation.
3. Take completion and latency for criteria 6–7 directly from run logs.
4. Flag critical failures: identity replacement, materially wrong garment, unsafe/incorrect anatomy, unusable artifact, or non-completion.

For each candidate, report overall means and distributions per criterion; results by clothing category and photo segment; completion rate, p50/p95 latency, infrastructure failures, and recoveries; repeat-seed variance; representative successes and failures; setup burden, VRAM use, reproducibility limits, and licensing/commercial-use review status.

Do not choose a winner from one overall average. A candidate must meet category and photo-segment floors and have no unresolved critical issue. If none qualifies, recommend a constrained follow-up evaluation rather than app work.

## Cloud-first compute, recovery, and notifications

### Default target

Use a cloud-first GPU environment with at least 24 GB VRAM, subject to later approval. Before any work, verify each candidate fits allocated VRAM and that its license and dependencies are compatible with intended evaluation use.

### Reconnect, recovery, and checkpointing

- Version the manifest and assign each batch a run ID.
- Keep configurations, checkpoints, partial outputs, logs, and a completed-case ledger in durable storage; store inputs by reference.
- Persist progress after every generated image, so an interrupted run resumes only missing case/seed pairs.
- On reconnect, validate environment and artifact integrity, issue a recovery notification, and resume from the ledger without overwriting evidence.
- Retry only transient logged technical failures; preserve originals and reasons for any replacement.

### Explicit status notifications

For every **queued, started, checkpointed/paused, recovered, completed, failed, and blocked** run, send a concise notice with run ID, candidate, batch progress, timestamp, and next action.

### Optional RTX 2060 fallback

The local RTX 2060 may be used only as a manual fallback after a written compatibility verification of usable VRAM, supported software/runtime, model memory demand, expected latency, and sample output quality. Treat it as a separate environment: never silently substitute it for the 24 GB cloud baseline or merge its latency figures.

## Decision rule and approvals required

Recommend a candidate only if it meets the provisional targets, is reproducible enough to operate, and has no unresolved licensing, privacy, or category-equity concern. State whether a second pilot is needed and what it resolves.

Seek approval separately before:

1. installing/evaluating candidate models;
2. choosing a cloud GPU provider, budget, and data-handling approach;
3. using the consented 30-case manifest and reviewer rubric;
4. conducting any RTX 2060 compatibility check; and
5. undertaking post-evaluation integration or consumer-app work.

## Future modular roadmap (not current scope)

After a validated single-garment baseline, evaluate each of these independently: multi-garment try-on, multi-angle customer photos, interactive 3D/360-degree views, size recommendation, and versioned model improvements with regression testing against this pilot baseline. No module should ship or count as an improvement unless it preserves or improves all eight criteria against the approved version.
