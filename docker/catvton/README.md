# Official CatVTON / RunPod preparation

Prepared 2026-10-16. **Not deployed, built, or GPU-tested here.** Docker is not installed on the local Windows host. No model weights were downloaded, no GPU was rented, and no existing notebook, private photograph, or previous result was changed. This is an isolated Linux container, not another notebook environment repair.

## What is frozen

The [official installation guide](https://github.com/Zheng-Chong/CatVTON/blob/999bdbe81e6008a3f5749af7c1e0b0fa3d21b48e/INSTALL.md) specifies Python **3.9.0**, installation of its requirements, and Detectron2/DensePose for automatic masking. It requires matching Torch/toolkit CUDA versions, but does not prescribe a CUDA release. The [official requirements](https://github.com/Zheng-Chong/CatVTON/blob/999bdbe81e6008a3f5749af7c1e0b0fa3d21b48e/requirements.txt) pin:

| Component | Upstream requirement | Container choice |
|---|---|---|
| Python | 3.9.0 | Base-image Python 3.10; checked at build/runtime, exact patch frozen by image digest |
| Torch / TorchVision | 2.1.2 / 0.16.2 | Same; supplied by official PyTorch image |
| CUDA / cuDNN | Matching toolkit/runtime | CUDA 12.1.1 toolkit, Torch CUDA 12.1, cuDNN 8 devel image |
| Diffusers / Transformers | 0.29.2 / 4.27.3 | Same |
| Accelerate / HF Hub | 0.31.0 / 0.23.4 | Same |
| NumPy / SciPy / Pillow | 1.26.4 / 1.13.1 / 10.3.0 | Same |
| OpenCV | opencv_python 4.10.0.84 | Only opencv-python-headless 4.10.0.84; required by DensePose, no duplicate cv2 provider |
| xFormers / Ninja | 0.0.23.post1 / 1.11.1.1 | Same |
| Gradio / Matplotlib | 4.39.0 / 3.9.1 | Same, but no Gradio server is started |
| Other upstream pins | PyYAML 6.0.1, setuptools 51.0.0, scikit-image 0.24.0, tqdm 4.66.4 | Same |

Python 3.10 is an explicit packaging deviation to retain the digest-pinned official PyTorch image, not a claim that upstream documented 3.10. All selected package metadata accepts 3.10. Its runtime/native compatibility still needs the container build. Matplotlib 3.9.1 is yanked because of its Windows wheels; its [release metadata](https://pypi.org/pypi/matplotlib/3.9.1/json) explicitly says the Linux wheels are functional. Keep that upstream pin for this Linux-only evaluation; do not install this lock into Windows, Kaggle, or Colab.

Source revisions:

- CatVTON: `999bdbe81e6008a3f5749af7c1e0b0fa3d21b48e` (official main observed during preparation).
- Detectron2 **and** its DensePose project: `2a420edb307c9bdf640f036d3b196bed474b8593` (historical source before August 2024, selected to match this older stack; native compatibility unverified).
- Base image: `pytorch/pytorch:2.1.2-cuda12.1-cudnn8-devel@sha256:a5de097b482f5927baf2322f4419f11044bfe4f08c7b7593dbaff8e41d03a204`, verified against Docker Registry metadata for linux/amd64.

`requirements.lock` pins 127 distributions, including required transitive dependencies. Detectron2 and DensePose install with `--no-deps` to prevent DensePose's moving Git dependency from replacing the frozen checkout. SCHP's original InPlaceABN CUDA extension is compiled by its import during the image build; it is **not** replaced with a custom parser or BatchNorm patch. The devel image supplies nvcc, and `TORCH_CUDA_ARCH_LIST=8.9` targets RTX 4090 even on a build machine without a GPU. Build failure means stop and inspect the log, not substitute a manual mask.

Reproducibility boundary: source/checkpoint commits, base digest and Python distribution versions are fixed. OS utility packages come from Ubuntu repositories, and source-package compiler outputs have not been made byte-identical. Build records include `pip freeze` and OS package versions. After a successful build, deploy the **resulting image digest**, not a mutable tag; retain the build log and registry image. This is an older research stack, not a security-hardened public service.

## Checkpoints and access

`manifest.json` lists every required file, byte size and SHA256 (LFS weights) or Git-blob SHA1 (small configuration files). Verification happens before deserialization.

| Repository | Frozen revision | Files used |
|---|---|---|
| `zhengchong/CatVTON` | `2969fcf85fe62f2036605716f0b56f0b81d01d79` | mix-48k-1024 attention; DensePose R50-FPN checkpoint and two YAMLs; SCHP ATR and LIP checkpoints |
| `runwayml/stable-diffusion-inpainting` | `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb` | UNet, scheduler, feature extractor and safety checker |
| `stabilityai/sd-vae-ft-mse` | `31f26fdeee1355a5c34592e401dd41e45d25a493` | VAE config and safetensors |

All three repositories reported public/ungated access through anonymous Hugging Face metadata requests. No token is currently needed according to that metadata; actual large-file transfers remain untested. Stop on any access error. Do not put tokens in the Dockerfile, image, Git, or logs.

Only these components are fetched (about 5.6 GiB); no full dataset, text encoder, alternate attention model, or duplicate VAE is downloaded. The official pipeline hardcodes the VAE repository without a revision parameter. To preserve its source unchanged, the runner binds `refs/main` to the frozen VAE commit **in this container's dedicated cache**, then starts inference in a fresh offline process. The base and attention checkpoints use verified local snapshot paths. No online moving-branch lookup or loading monkeypatch is used during inference.

Some official weights use Python pickle (`.bin/.pth/.pkl`). Checksums identify the approved upstream files; they do not make arbitrary pickle files safe. Never replace these with untrusted checkpoints.

**Commercial restriction:** CatVTON code/checkpoints/demo are [CC BY-NC-SA 4.0 / noncommercial](https://github.com/Zheng-Chong/CatVTON/blob/999bdbe81e6008a3f5749af7c1e0b0fa3d21b48e/README.md). Running on RunPod does not grant commercial rights. The base model has [CreativeML OpenRAIL-M conditions](https://huggingface.co/runwayml/stable-diffusion-inpainting); review all bundled component and example-image rights before any use beyond evaluation. Developer samples are a smoke test, not proof of training-data independence or generalization.

## Build and deployment procedure (not executed)

Do not deploy/rent yet. First use an available Linux/amd64 Docker builder (or Docker Desktop Linux mode). Building needs Internet access, substantial disk space and RAM for native compilation, but no GPU or model weights. From the project root:

```sh
docker build --platform linux/amd64 --progress=plain -t catvton-official:999bdbe docker/catvton
docker run --rm catvton-official:999bdbe python /opt/catvton-runner/verify_lock.py
```

The build must pass dependency checks, source identity checks, Detectron2 native import, SCHP native compilation, and CatVTON imports. **These commands have not passed here.** Do not rent a GPU merely to discover a CPU build error. If any command fails, retain the full build output and stop; no automatic package changes are provided.

After separate deployment approval, push the built image to a private registry and record its immutable digest. In a [RunPod custom template](https://docs.runpod.io/pods/templates/create-custom-template), select that image digest, one RTX 4090, and mount persistent storage at `/workspace`. Keep the default `sleep infinity` command: it deliberately performs no inference. No HTTP/SSH service is included; use RunPod's web terminal. Plan approximately 50 GB container disk and 20 GB persistent storage, with at least 16 GB system RAM (32 GB preferred); these are conservative planning allowances, not measured requirements.

Prefer a [network volume](https://docs.runpod.io/pods/storage/types) when results must survive Pod deletion. An ordinary volume survives stop/restart but is lost when the Pod is terminated; the container filesystem is not durable. Storage still has costs even when a GPU is stopped. Do not create or pay for any resource until approved. Back up results before deleting a Pod or volume.

Host prerequisites: an NVIDIA driver compatible with CUDA 12.1 and NVIDIA Container Toolkit if using Docker directly. CUDA 12.x minor compatibility requires Linux driver >=525.60.13; a current supported driver is preferable. The host `nvidia-smi` CUDA number may be newer than the container toolkit. See [NVIDIA compatibility guidance](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html). The runner checks actual CUDA operations rather than inferring compatibility from that label.

## One official example

In the approved container, an optional no-weight check is:

```sh
python /opt/catvton-runner/run_example.py --check
```

After execution approval, this single command performs preflight, verified checkpoint downloads, official automatic masking and **one** inference:

```sh
python /opt/catvton-runner/run_example.py --execute
```

For an existing local RTX 4090 Docker host, the equivalent is:

```sh
docker run --rm --gpus device=0 --shm-size=8g -v catvton-data:/workspace catvton-official:999bdbe python /opt/catvton-runner/run_example.py --execute
```

Do not run that command now. On a future approved Pod, a web-terminal disconnect can interrupt foreground commands; use `nohup python /opt/catvton-runner/run_example.py --execute > /workspace/catvton-launch.log 2>&1 &` if necessary, and follow the durable run log after reconnecting. Pod shutdown still interrupts the job.

The reference [app workflow](https://github.com/Zheng-Chong/CatVTON/blob/999bdbe81e6008a3f5749af7c1e0b0fa3d21b48e/app.py) is exposed as Gradio, while its dataset CLI expects full datasets. Our small headless runner only orchestrates the same official helpers/classes and records evidence; it does not reimplement denoising, parsing, pose detection, or mask morphology. No code is imported from our notebooks or old experiment helpers.

- Official examples: person `person/men/model_5.png`, garment `condition/upper/21514384_52353349_1000.jpg`, under upstream `resource/demo/example`. Their Git-blob hashes are checked. This pair is selected from the developers' galleries, not an upstream golden-output test pair.
- Official person crop, garment white padding, AutoMasker (`upper`, DensePose + both SCHP parsers), then official blur factor 9. Blank/malformed parsing or mask maps stop execution; there is no manual fallback.
- App defaults: 768x1024, BF16, TF32 enabled, mix attention, 50 DDIM steps, guidance 2.5, seed 42, eta 1.0, one image, safety checker enabled. RTX 4090 supports native BF16; the previous T4-specific FP16 configuration is not reused.
- An explicit global Torch seed is additionally set because upstream VAE sampling uses global RNG. This aids repeatability but is not a promise of bitwise parity with an earlier interactive app session.
- The masker remains loaded during generation, matching app residency. Its internal computations remain upstream precision; there is no blanket BF16 cast of parsing models.

## Results, measurements and recovery

All data lives below `/workspace/catvton`:

```text
cache/huggingface/          pinned reusable model cache
runs/<UTC>-<unique-id>/     configuration, logs, errors, metrics and PNGs
runs/<UTC>-<unique-id>.zip  downloadable result/report archive, no weights
```

Saved PNGs include the prepared official inputs, DensePose/SCHP maps, binary automatic mask, blurred inference mask, `mask-preview.png`, `result.png` and four-panel `comparison.png`. Inspect the mask and full-resolution result for collar/sleeve/hem coverage and face/hair/hands/trouser preservation. Upstream upper-body masking may include arm areas to accommodate sleeves; neither a nonempty mask nor completion proves correct anatomy. A safety-checker placeholder is retained but reported as a failure, not a try-on success. No seed retry is automatic.

The runner checks available GPU/system RAM before downloads and again before loading. It records model loading (pipeline **plus masker**), automatic-mask time and synchronized inference time separately, with Torch peak allocated/reserved GPU GiB. These peaks include resident models, are reset per stage, and are **not** whole-device driver-memory peaks. Image saving, download time and queue time are outside inference timing; timestamps/logs retain surrounding stage evidence. Actual values remain unknown until execution.

Statuses and exact Python tracebacks are durable. Native crashes produce a nonzero worker exit in the supervisor log. A machine kill cannot run a final export; already-written files remain on persistent storage. Downloads reuse verified cache files. No mid-denoising resume is supported. After investigating an interruption and approving recovery:

```sh
python /opt/catvton-runner/run_example.py --execute --recover PRIOR_RUN_ID
```

Recovery validates configuration, preserves the prior directory, rechecks the environment and starts a new identified image attempt. Completed, hash-verified outputs are not regenerated. An automatic retry loop is deliberately absent. Keep this storage outside Git; the Docker build context allowlist excludes every photograph, result, credential and notebook from the local project.

## GitHub Actions build attempt (prepared, not executed)

Use `.github/workflows/catvton-docker.yml` only after approval. It is manual-only,
uses standard `ubuntu-22.04`, and leaves this Dockerfile, lock, upstream source,
masking, and model runner unchanged. There is no paid-runner, GPU, or retry fallback.

### Feasibility and cost gate

As checked on 2026-10-17, GitHub documents these standard x64 Ubuntu allocations:

| Repository | vCPU | RAM | SSD allowance |
|---|---:|---:|---:|
| Public | 4 | 16 GB | 14 GB |
| Private | 2 | 8 GB | 14 GB |

Sources: [runner specifications](https://docs.github.com/en/actions/reference/runners/github-hosted-runners),
[six-hour job limit](https://docs.github.com/en/actions/reference/limits),
[Actions allowance and billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions).
Public standard-runner compute is free; private runs consume the owner's allowance
(GitHub Free lists 2,000 minutes/month). The owner's remaining allowance, artifact
storage and spending limits have NOT been verified. Failed/preflight runs also use
minutes. Review Billing and usage and enable a stop-usage budget before dispatch;
the workflow checkbox records your confirmation, not an automated billing audit.
Do not make the repository public to obtain more resources.

The heavy CUDA devel base, 127 pinned packages (including additional NVIDIA wheels),
Detectron2/DensePose compilation, SCHP extension compilation and retained Docker
layers make the documented 14 GB disk allowance unsuitable as a build guarantee.
The admission policy is at least **2 CPUs, 12 GiB available RAM, and 60 GiB free on
every relevant Docker/containerd/temp filesystem**. These are conservative safety
thresholds, NOT measured peak requirements or proof that 60 GiB will suffice.
The earlier 150-200 GB CPU-builder recommendation was provisioning headroom.
The normal documented allocations are expected to stop at preflight (disk, and
also RAM for private runners). Actual measured values and each blocker are saved.
No SDK deletion, storage remounting, swap workaround or cache pruning is attempted.
Do not weaken the gate simply to force a run through. A blocked preflight is NOT
a compiler failure; no real compilation compatibility claim can then be made.

### Minimum user actions after approval

1. Commit/push the reviewed workflow, `ci.py`, this README, and its tests to the
   repository's default branch. Pushing does not trigger this workflow. Do not
   include photographs, datasets, weights or results in the commit.
2. In GitHub open **Actions -> CatVTON Docker build and validate -> Run workflow**.
   Select the default branch, leave mode at **preflight**, and check the allowance
   confirmation only after checking billing. No personal access token is required.
3. Download `catvton-build-<run-id>-<attempt>` from the run's Artifacts section.
   If preflight is blocked, stop and retain `preflight.json`/`preflight.log`; do not
   repeatedly rerun or automatically switch to paid infrastructure.
4. Only after a passing preflight AND approval to build/publish, dispatch once with
   mode **build-and-publish**. The resource gate runs again on the new runner.
   Jobs on a non-default branch or without allowance confirmation are skipped.

The workflow physically stages only `Dockerfile`, `requirements.lock`,
`manifest.json`, `verify_lock.py`, `run_example.py`, and `.dockerignore`. It rejects
symlinks, missing/oversized inputs and changes to the exact deny-by-default
allowlist. Neither the repository root nor private photo/result folders become
the Docker context. Upstream public example assets still come from the pinned
official source checkout inside the image.

### Validation, publication and privacy

The same image must build, pass `verify_lock.py` (including `pip check` and Git
revision checks), and pass native/CatVTON imports in a network-disabled container
before any push. These CPU tests do not prove CUDA execution or inference quality.
`run_example.py --check` requires a GPU and is NOT run on the Actions CPU runner.

Only `contents: read` and job-scoped `packages: write` are requested. Checkout
credentials are not persisted. The built-in `GITHUB_TOKEN` is supplied only to
privacy/publish steps, never to the Docker build. There are no PAT/RunPod secrets.
The destination is `ghcr.io/<owner>/<repository>-catvton`, with a unique
`sha-<commit>-run-<id>-<attempt>` tag; existing tags/results are not overwritten.

Existing public/internal packages are rejected before building and again before
pushing. New packages default to private; post-push metadata must confirm private
visibility. API failures stop the workflow. A pre-push 404 can also mean an
inaccessible package, in which case publication may fail; it is not proof of
nonexistence. Do not change package visibility concurrently with a run. No API
permission escalation or automatic visibility change is attempted. A failure
after push can leave a published image; inspect it before another attempt.
See [GHCR authentication and visibility](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).

After push, the workflow reads the registry digest and verifies that reference
with `docker buildx imagetools inspect`. Only then is `deployment-image.txt`
written and displayed in the run summary. The private package is durable beyond
runner deletion; do not treat an Actions artifact as the image. Container-registry
storage/bandwidth is currently free under [GHCR billing policy](https://docs.github.com/en/billing/concepts/product-billing/github-packages),
but small diagnostic artifacts consume Actions storage and expire after one day.
Download them promptly. No large image archive or remote build cache is uploaded.

### Progress, failures and recovery

Build output is live and retained in `build.log`; resource snapshots print every
60 seconds and are retained in `resources.jsonl`. Build elapsed time and process
resource measurements come from `/usr/bin/time` (not GPU memory measurements).
Installed-package lists, source/context hashes, image identity, validation output,
push logs, final disk/RAM diagnostics and exact Python tracebacks are retained.
Artifact upload is attempted on failure/cancellation, but a hard runner loss or
six-hour platform termination can prevent final export; GitHub's streamed logs
are the remaining evidence. There is no 90-minute healthy-build cutoff.

A quiet log alone is not a stall: check resource samples and compiler output.
If it remains inactive, inspect the logs before manually cancelling the run.
OOM, disk-full, nonzero compiler exit or permission errors stop the attempt.
Do not patch dependency pins without investigating the exact error. Closing the
browser does not cancel Actions; use **Cancel workflow** if abandoning a run.
The hosted runner is released when the job ends. No RunPod compute is involved.
An SSH/browser disconnect does not require a rerun. Runners/caches are ephemeral;
an approved rerun starts fresh, not from an interrupted compilation layer. Preserve
the failed run's artifact before retrying; do not start an automatic retry loop.

### RunPod handoff is separate

Only after a verified digest exists and deployment is approved, configure RunPod
to pull that exact digest, attach the existing persistent volume at `/workspace`,
and run `python /opt/catvton-runner/run_example.py --check` on one RTX 4090 before
any model execution. Do not start RunPod while debugging a CPU build. A private
GHCR pull from RunPod requires registry authentication: the Actions job token is
temporary and cannot serve as a permanent RunPod credential. A GitHub classic PAT
with only `read:packages` (and SSO authorization if applicable) is the documented
external-pull method; create/configure it privately only at that later stage, not
in Git or this workflow. No such token is requested now.

## Validation report / change log

2026-10-17: added the manual GitHub Actions workflow, stdlib-only CI safeguards and
11 offline safety tests; expanded this README. The existing Dockerfile, model
implementation, dependency pins, notebooks, photographs and prior results are
unchanged. Action revisions were verified using read-only GitHub tag queries.
The 11 new safety tests and 13 existing Docker-wrapper tests pass locally.
Actionlint 1.7.12 passes after correcting an invalid job-level runner-context
reference; its downloaded release archive was SHA256-verified. All six
multi-line Bash workflow blocks pass Git Bash syntax checking (not execution).
The complete offline suite ran 98 tests: 91 passed and 7 existing Kaggle notebook
tests errored with `ModuleNotFoundError: No module named 'cv2'` in this local
validation interpreter. No unrelated dependency installation or test edits were
made. `git diff --check` passes. Read-only Git remote access succeeded, but an
anonymous repository API lookup returned 404 and no authenticated Actions CLI/API
session or account allowance was established. No push or dispatch was attempted.
This is preparation, not a successful Actions build, GHCR push, or GPU verification.
No image digest is available until the approved workflow succeeds.

2026-10-16: added only this Docker preparation folder and `tests/test_runpod_catvton.py`. AGENTS.md, evaluation plan, notebooks and previous experiments are unchanged.

- Passed: official source/requirements/example-path inspection; Docker Registry base-image metadata; public checkpoint metadata and recorded hashes; Python 3.10/Linux required-dependency metadata audit of 127 exact distribution pins (no missing pins or incompatible required version constraints).
- Passed locally: Python syntax, no-action default and CLI help, checksum/corruption handling, durable statuses, exception preservation, immutable-source/configuration checks, official-only algorithm wiring, mocked revision-safe downloads/recovery and limited build-context tests. Full repository suite: **87 tests passed**, including 13 new Docker-wrapper tests; these are offline tests, not GPU evidence.
- Not run: Docker build/parser validation, actual `pip check` inside the image, Linux imports, Detectron2/SCHP compilation, checkpoint byte downloads, RunPod access, GPU preflight, masking, loading, inference or image-quality review. No timings/VRAM measurements/result image exist for this environment.
- Main remaining risk: the official native masking extensions must compile and execute with the frozen toolkit/stack. Metadata agreement alone cannot establish this. The build and GPU gates fail closed; no fallback or claimed successful inference.

Suggested commit message: `Add pinned official CatVTON Docker evaluation setup for RunPod`
