# CatVTON output quality investigation

2026-10-16. **Investigation and experiment preparation only. No new GPU inference has run.** The first test proves that this configuration executes on a T4, not that it produces acceptable clothing. Keep the model and working dependencies; investigate mask coverage and garment conditioning first.

## Findings and evidence

The original archive is `D:/Downloads/catvton-t4-20261015T131800Z.zip`. Its SHA256 is `f8360c5b7fd5d6ebb9ba93b112c1fb55a89106ec5b43e1198546a323d8d55787`. It remains unchanged. It contains result.png, mask.png, environment.txt and metrics.json, but not the input images or random-number states.

| Finding | Evidence and confidence |
|---|---|
| Actual quality defects | Confirmed visually: white neckline/cuffs/hem, blurry shoulder and sleeve transitions, and missing small orange-garment hem label. Face, hands and pose look broadly preserved; this is not an independent identity score. |
| Mask alignment | Confirmed: saved 768x1024 mask equals the earlier preset pixel-for-pixel; no accidental mask substitution or crop offset. White area is 31.299% of the image. Most visible shirt fabric is covered. Face, exposed arms, hands and trousers are excluded at inspected landmarks; edge-perfect segmentation is not established. |
| Very tight clothing boundary | Confirmed geometry; causal importance is a hypothesis. The mask follows the original silhouette, leaving little room for a different sleeve or shoulder shape. Prior skin-landmark tests did not validate an optimal inpainting region. |
| Missed collar fabric | Confirmed at (384,307): the original prepared photo is pale shirt fabric, RGB (234,232,246), but the saved mask is 0. B explicitly includes this missed point while retracing the neck protection boundary. This is a specific mask defect, not proof that it explains every edge artifact. |
| White edges are not all missed mask pixels | Confirmed: result pixels at (150,590), (590,595), (350,894) are pale, while their saved mask value is 255 (replace). Thus simply claiming all white bands were outside the mask is incorrect. Near-edge context, latent downsampling and learned garment structure remain possible contributors. Coordinates are in the 768x1024 result. |
| Garment contains distractors | Confirmed visually: hanger, holding hand/arm and background remain in the conditioning image. They may influence generation, but no controlled result yet proves they caused these defects. |
| Resolution and resize policy | Confirmed code match with upstream: center-crop person, aspect-preserving white padding for garment. Person crop is (0,249,2994,4241), removing some top/bottom framing. Garment becomes 682x1024 with 43-pixel side padding. The garment itself occupies less of that image because the original contains large margins. No aspect-ratio stretching bug found. |
| Same seed is not complete reproducibility | Confirmed source issue: pipeline VAE encoding samples from the global Torch RNG, separate from the dedicated diffusion generator. The old run did not save that state. A new seed-555 run need not exactly reproduce the archived image. |
| Model or precision failure | Not established. The run completed in 119.066 seconds with 3.574 GiB allocated / 4.551 GiB reserved GPU peaks. No inference error was recorded. There is no evidence that increasing VRAM, training, or switching to BF16 would fix these boundaries. |

The original normalized PNG byte hashes cannot be reproduced locally with the current image encoder; that alone does not prove different pixels. The archive lacks those PNGs for decoded-pixel comparison. Source JPEGs are verified by decoded RGB hashes in the helper; all new cases share exactly those prepared pixels. Treat the historical output as A0, not a bit-exact replay target.

## Comparison with official CatVTON

Reference is commit `7818397f25613beedb3d861a34769f607cfcf3b1`, not a moving branch.

- The notebook follows official person cropping and garment padding. The official app also does not automatically remove the garment background or hanger. Cleanup is an explicit experimental intervention, not a missing standard step. Its defaults include 768x1024, 50 steps and guidance 2.5, matching this test. The app accepts manual masks as well as automatic ones. [Official app](https://github.com/Zheng-Chong/CatVTON/blob/7818397f25613beedb3d861a34769f607cfcf3b1/app.py)
- Our executed preset bypassed the notebook's blur and supplied a binary mask. The app applies blur factor 9; the pipeline later thresholds the mask and reduces it to the latent grid. Blur is not equivalent to guaranteed soft compositing at the final border. The pipeline returns a decoded full image, not a guaranteed copy of every unmasked pixel. DDIM eta defaults to 1.0; make it explicit in all new runs. [Pipeline](https://github.com/Zheng-Chong/CatVTON/blob/7818397f25613beedb3d861a34769f607cfcf3b1/model/pipeline.py), [utilities including VAE sampling](https://github.com/Zheng-Chong/CatVTON/blob/7818397f25613beedb3d861a34769f607cfcf3b1/utils.py)
- The official automatic mask uses DensePose and two SCHP parsers, protected body/clothing regions, expansion and smoothing. An upper-body mask can cover arm regions to accommodate clothing; it is not just an exact shirt outline. D must be reviewed for face/hands/trousers and unintended skin changes. [AutoMasker](https://github.com/Zheng-Chong/CatVTON/blob/7818397f25613beedb3d861a34769f607cfcf3b1/model/cloth_masker.py)
- Keep FP16, TF32 off and compilation off on T4. These differ from the app's BF16/TF32 defaults but are deliberate hardware accommodations. Keep the existing private-test safety-checker setting constant; do not introduce a public demo. The attention model is mix-48k-1024 and the inpainting base is the same mirror named upstream.
- Dependencies differ deliberately: Diffusers 0.31.0 is pinned rather than Git main; Accelerate 0.34.2 resolves the earlier PEFT import failure. The minimal notebook omits the automatic-mask stack. Do not apply the entire upstream requirements file to the working runtime. [Official requirements](https://github.com/Zheng-Chong/CatVTON/blob/7818397f25613beedb3d861a34769f607cfcf3b1/requirements.txt)

Model revisions frozen in the helper: CatVTON `2969fcf85fe62f2036605716f0b56f0b81d01d79`, base `d260cf3646fe94c6d5d70820b77512f836d7cce2`, VAE recorded as `31f26fdeee1355a5c34592e401dd41e45d25a493`. The historical loader hardcodes the VAE repository without enforcing that revision. Reuse the same loaded pipeline across A-D; after a runtime replacement, verify the actual VAE revision before claiming checkpoint equivalence. Do not re-resolve latest model revisions in step 4.

## Four controlled experiments

All new cases use T4, one image, FP16, 768x1024, seed 555, 50 steps, guidance 2.5 and eta 1.0. Reset global and dedicated RNGs immediately before EACH inference. This common correction differs from historical A0; no seed cherry-picking. Same-seed GPU execution is still not a cross-platform bitwise guarantee.

| Case | Person and garment | Mask | Intended comparison |
|---|---|---|---|
| A | Existing inputs | Exact mask read from original ZIP | Fresh controlled baseline; retain A0 separately |
| B | Same as A | Proposed 8-pixel expansion with traced skin/trouser exclusions, still binary | A vs B tests coverage only; improvement not assumed |
| C | Same person; cutout of same orange shirt on white, unchanged canvas/scale | Exactly B mask | B vs C tests removal of background/hand/hanger; no relighting or invented fabric |
| D | Original inputs, NOT cleaned C garment | Official AutoMasker upper mask and app blur factor 9 | A vs D tests the official masking workflow as a bundle, not one morphological operation |

B can include a small background allowance around the shirt; inspect skin contacts and the trouser hem before approval. C's polygon cutout retains the original visible garment pixels and hem label; it cannot recover fabric hidden by the hanger. No tighter crop is included, because that would also change conditioning scale. D includes unavoidable automatic-mask computation/dependencies and may generate a different silhouette. Do not interpret C vs D as isolating one cause.

## Prepared helper and execution instructions

`notebooks/catvton_quality_experiments.py` is an add-on, not a replacement notebook. Importing it does nothing. `prepare` runs only Pillow/standard-library operations. Both GPU entry points reject execution unless explicitly approved; keep approval false until the user authorizes experiments.

After approval, upload the helper and original result ZIP to the PRIVATE Colab runtime. Retain normalized originals from step 6, or upload the exact two supplied JPEGs. Do not put photographs, results, caches or notebook output cells in Git.

Preparation cell, using existing step-6 file paths:

```python
import importlib.util
spec = importlib.util.spec_from_file_location("quality", "/content/catvton_quality_experiments.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)
quality_root = quality.prepare(
    person_path, garment_path,
    "/content/catvton-t4-20261015T131800Z.zip",
    "/content/catvton_quality_01",
)
from IPython.display import display
display(quality.rgb(quality_root / "B-mask-preview.png"))
display(quality.rgb(quality_root / "garment-clean.png"))
```

If that directory already exists, inspect/reuse its manifest; do not delete or overwrite it. `prepare` deliberately refuses reuse. Uploading the original JPGs instead requires replacing person_path and garment_path arguments with their actual uploaded paths. Wrong pixels or the wrong baseline archive stop preparation.

### D requires a separate compatibility gate

D is prepared as a guarded adapter, **not currently runnable in the minimal installation**. It imports OpenCV, Detectron2/DensePose and SCHP. The old environment has three OpenCV distributions declaring NumPy >=2, incompatible with the existing NumPy 1.26.4 pin; previously unused OpenCV now becomes relevant. Detectron2/DensePose native compatibility with Python 3.12, Torch 2.4 and CUDA 12.1 has not been established. SCHP uses its additional parsing stack too.

Before D: separately approve and review a compatible masking environment and the official DensePose/SCHP weight download at the frozen CatVTON revision. Review dependency resolution without altering the inference pins. If a compatible stack cannot be established, report D blocked; do not substitute a different masker. A separate approved preprocessing environment may export D's mask and parsing maps for the unchanged inference environment; record both environments and checkpoint hashes.

Once that gate passes, use the pinned source on sys.path and a local frozen snapshot containing DensePose and SCHP directories (including their referenced YAML files). Do not import app.py: it initializes models and UI at module import. Before loading the try-on model, run only after approval:

```python
# Keep False until masking execution and asset setup have been approved.
APPROVE_D_MASK = False
quality.prepare_official_mask(quality_root, attn_path, approved=APPROVE_D_MASK)
```

Review the saved D-mask.png and parsing maps. The adapter releases the masker after preparation. Then load one try-on pipeline for all A-D. If A-C already ran before D's environment changes, compare environments/weights and disclose differences, or request permission for a fresh matched batch. Never silently combine incomparable timings.

### Execute one selected case only after approval

Use the established environment checks, not Run all. Preserve fixed checkpoint revisions when recovering a lost session. Do not reload an already loaded pipeline. Run this cell separately for A, then B, then C, then D only if ready:

```python
APPROVED = False       # Change only after explicit experiment approval.
INPUTS_REVIEWED = False  # Change only after reviewing this case's mask/garment.
CASE = "A"            # One case at a time; no automatic loop.
case_dir = quality.run_case(
    quality_root, CASE, globals(),
    approved=APPROVED, inputs_reviewed=INPUTS_REVIEWED,
)
display(quality.rgb(case_dir / "result.png"))
```

Each run records configuration, input hashes, environment, elapsed inference time, allocated/reserved GPU peaks, errors and blank review fields. The inference timer excludes preprocessing/model load and result serialization. GPU peaks include the loaded try-on model. Cache clearing before each case standardizes reserved-memory accounting; do not compare these peaks to A0 as if measurement policy were identical. D preprocessing time is separate. Keep masker models out of the inference measurement.

After EACH case, download a private batch archive before disconnection:

```python
import shutil
from datetime import datetime, timezone
from google.colab import files
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
files.download(shutil.make_archive(str(quality_root) + "-" + stamp, "zip", root_dir=quality_root))
```

Recovery is file-based: restore the private archive, validate manifest hashes and runtime/weights, then select only a case with no prior run directory. A case left started is interrupted, not completed. Preserve failed directories; retries need a new batch directory and explicit approval. No mid-image resume or automatic rerun is supported.

## Measurement and comparison

Only A0 has a generated result today: 119.066 seconds, allocated/reserved peaks 3.574/4.551 GiB, completed. A/B/C/D timings and scores remain unmeasured.

After approved runs, `display(quality.comparison(quality_root))` shows A-D side by side and labels missing cases NOT RUN. Save that returned image outside Git. Review full-resolution outputs and close-ups as well; the contact sheet is a reduced preview.

For each case, rate 1-5 independently where practical: face/identity (face, hair, skin); color/design (orange shade, neckline, sleeve shape, hem label); proportions (shoulders, torso, arms/hands); photorealism (seams, lighting, boundary halos). List exact visible defects. 1 means unacceptable, 3 usable with noticeable defects, 5 excellent. Leave missing scores null, not zero. Save reviewer/date and ratings in a separate review JSON; do not overwrite measured metrics. No ground-truth photo of this person in the orange shirt exists, so physical fit accuracy is unverified. Four variants of one pair do not evaluate category coverage, repeatability or the 30-case acceptance gate.

## Limits and next decision

The improved-mask and cleanup candidates are locally inspectable, not proven fixes. D compatibility, exact historical VAE identity, GPU repeatability and quality improvements remain unverified. No training, model changes, paid GPUs, new inference or package changes are authorized by this preparation. Request approval before executing experiments. Existing CatVTON noncommercial licensing remains a separate deployment restriction.

Change log: 2026-10-16 added this investigation and the separate helper/tests. Existing notebook, preset, AGENTS.md, evaluation plan and historical archive are unchanged.

Validation: 22 offline tests passed, including all existing notebook code-cell compilation checks, explicit execution gates, crop/padding geometry, protected-region exclusion and retained garment pixels. CPU preparation with the actual supplied photographs and archived mask passed input/hash checks; B/C use identical masks. Candidate previews were inspected locally. nbformat is unavailable locally, so full notebook schema validation was not performed; no dependency was installed. The helper's GPU execution and D adapter remain unexecuted.
