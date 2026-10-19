# FASHN VTON v1.5 — RunPod Preparation Report

**Prepared:** 19 October 2026  
**Status:** Preparation complete; no RunPod resource was started or modified, no package or weight was downloaded, and no GPU inference was run.

## Decision summary

Proceed to one paid smoke-test milestone only after approval. Use the existing RTX 4090 Pod **if and only if** the supplied preflight confirms Ubuntu 22.04, Python 3.11, one RTX 4090 with at least 23,000 MiB VRAM, `/workspace` mounted to the 50 GB network volume, and at least 25 GiB free. A different template is not presently justified. If any check fails, stop before installation and review the exact output.

The procedure keeps the official FASHN inference implementation unchanged. It pins the source and checkpoints, installs an isolated environment under `/workspace`, downloads only public required weights, runs the developers' example first, and runs the private person/orange-shirt pair only after the official result is saved and reviewed.

## Confirmed official requirements

- Official FASHN source: `fashn-AI/fashn-vton-1.5`, pinned to commit `7c0f10af3f91ad4048fe9729c470a13ef905d25a` (package version 1.5.0).
- The source declares Python 3.10 or newer and classifiers through Python 3.12. Its direct requirements include PyTorch, TorchVision, Safetensors, Hugging Face Hub, Pillow, NumPy, OpenCV, tqdm, einops, ONNX Runtime GPU, Matplotlib, and `fashn-human-parser`.
- The human-parser package adds effective minimums of PyTorch 2.2, Transformers 4.30, and OpenCV 4.8.
- The official pipeline automatically selects BF16 when `torch.cuda.is_bf16_supported()` is true. The official model card explicitly lists RTX 30xx/40xx GPUs as BF16-capable targets.
- The model works directly in pixel space. There is **no separate Stable Diffusion base model and no VAE checkpoint** to fetch.
- The official example defaults are one sample, 30 timesteps, guidance 1.5, seed 42, `segmentation_free=True`, and output around 576 × 864.
- `segmentation_free=True` does not eliminate all preprocessing models. The official pipeline still loads DWPose and the FASHN Human Parser and parses the person and garment.

Official references: [FASHN repository](https://github.com/fashn-AI/fashn-vton-1.5), [official model card](https://huggingface.co/fashn-ai/fashn-vton-1.5), [pinned project metadata](https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/7c0f10af3f91ad4048fe9729c470a13ef905d25a/pyproject.toml), and [official pipeline source](https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/7c0f10af3f91ad4048fe9729c470a13ef905d25a/src/fashn_vton/pipeline.py).

## Selected reproducible environment

This is our exact evaluation environment, not an upstream lockfile (the upstream project supplies lower bounds rather than a full lock):

| Component | Prepared version |
|---|---|
| OS | Ubuntu 22.04 |
| Python | 3.11 |
| GPU | One NVIDIA GeForce RTX 4090, 24 GB |
| PyTorch | 2.4.1+cu124 |
| TorchVision | 0.19.1+cu124 |
| CUDA wheel channel | 12.4 |
| ONNX Runtime GPU | 1.20.1 |
| NumPy | 1.26.4 |
| Transformers | 4.46.3 |
| Hugging Face Hub | 0.26.2 |
| FASHN Human Parser | 0.1.1 |
| OpenCV | 4.10.0.84 |
| Pillow | 11.0.0 |
| Safetensors | 0.4.5 |
| tqdm / einops / Matplotlib | 4.66.6 / 0.8.0 / 3.9.2 |

PyTorch officially publishes the 2.4.1/0.19.1 CUDA 12.4 pair. ONNX Runtime documents 1.20.x CUDA 12 packages as cuDNN 9 builds compatible with PyTorch 2.4 or later. This avoids the CUDA/cuDNN mismatch that can make DWPose silently fall back or fail. See [PyTorch's version table](https://pytorch.org/get-started/previous-versions/) and [ONNX Runtime's CUDA compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

The isolated virtual environment, pip cache, Hugging Face cache, source, weights, logs, and outputs all live under `/workspace/fashn-vton-eval`. They therefore remain on the network volume rather than the disposable container disk.

## Exact model files and access

All three Hugging Face repositories are public; no Hugging Face token or gated-model approval is currently required. An optional token may reduce rate limits, but it must be supplied as a RunPod secret/environment variable and never committed or pasted into logs.

| Component | Pinned revision | Required files | Approximate size |
|---|---|---|---:|
| FASHN VTON v1.5 | `7720683168567eb5a2a4c67f15116c6e29c83ded` | `model.safetensors` | 1.94 GB |
| FASHN-hosted DWPose | `548b5df25b84d9f4aac0611dfa1c2a7a12f15571` | `yolox_l.onnx`, `dw-ll_ucoco_384.onnx` | 217 MB + 134 MB |
| FASHN Human Parser | `1f80c34dbab321c5730dda5c3fea279fd3e97498` | repository snapshot, including `model.safetensors` and config | about 256 MB |

The prepared downloader passes these revisions explicitly and verifies the published SHA-256 values for the main model, parser model, and both ONNX files. It also pins the parser's cache reference so the unmodified official pipeline cannot silently load a later parser revision. After download, inference is forced offline.

## License finding — important decision gate

- FASHN VTON source and primary weights: Apache License 2.0.
- DWPose and YOLOX weights hosted by FASHN: Apache License 2.0 with attribution requirements.
- FASHN Human Parser package/model: inherits the NVIDIA Source Code License for SegFormer. Section 3.3 limits it to non-commercial research/evaluation use.

The present repository activity is evaluation, so this preparation stays within that stated purpose. However, the Apache license on the main model does **not** remove the parser's restriction. Do not approve commercial product integration without legal review, alternate commercially permitted preprocessing, or written permission. This is a licensing observation, not legal advice. Sources: [main license](https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/7c0f10af3f91ad4048fe9729c470a13ef905d25a/LICENSE), [DWPose card](https://huggingface.co/fashn-ai/DWPose), [parser license notice](https://raw.githubusercontent.com/fashn-AI/fashn-human-parser/f2771f2fb8655349e87e2869bbde7ace0bd06f2c/LICENSE), and [NVIDIA SegFormer license](https://raw.githubusercontent.com/NVlabs/SegFormer/master/LICENSE).

## Capacity and timing estimates

These are estimates, not measured RunPod results:

- **VRAM:** the official model card reports approximately 8 GB for inference. Allow 10–12 GB as an operational planning range because DWPose, the parser, framework allocations, and CUDA context also consume memory. A clean 24 GB RTX 4090 should have comfortable headroom. The supplied runner records both PyTorch peaks and whole-device `nvidia-smi` peak so ONNX allocations are included.
- **Inference time:** the official card reports roughly 5 seconds on H100. Estimate 8–20 seconds for one 30-step RTX 4090 generation after loading; this remains unverified.
- **Initial setup:** estimate 10–30 minutes, mostly downloads and installation, depending on network/cache. Model loading is estimated at 30–120 seconds. Stop and report if progress or logs stop changing for 10 minutes; do not reinstall automatically.
- **Storage:** public model assets total about 2.55 GB. A conservative full budget for the persistent venv, CUDA wheels/cache, source, weights, logs, and a few outputs is 15–25 GB. The 50 GB network volume is sufficient if the preflight confirms at least 25 GiB free.

RunPod documents that network-volume data survives Pod stop or termination and that `/workspace` is the default mount. Compute is billed by the second; network-volume storage continues to be billed. See [RunPod storage options](https://docs.runpod.io/pods/storage/types), [Pod management](https://docs.runpod.io/pods/manage-pods), and [Pod pricing](https://docs.runpod.io/pods/pricing).

## Single recommended execution sequence

Do not execute these commands until the user separately approves paid GPU execution.

### 1. Start and preflight

In the RunPod console, confirm the existing Pod still shows one RTX 4090 and the 50 GB network volume mounted at `/workspace`. Click **Start**, open its terminal, then run:

```bash
cd /workspace/virtual-tryon-ai
bash runpod/fashn_vton/preflight.sh \
  | tee /workspace/fashn-vton-preflight-$(date -u +%Y%m%dT%H%M%SZ).log
```

If the project is not already on the network volume, copy or privately clone this repository to `/workspace/virtual-tryon-ai` first. Do not copy the private photographs into the Git repository.

Preflight must show Ubuntu 22.04, Python 3.11, one RTX 4090 with about 24 GB total VRAM, `/workspace` mounted as the intended network volume, and at least 25 GiB free. If it does not, stop the Pod and send the log for review.

### 2. Install and download pinned public assets

```bash
cd /workspace/virtual-tryon-ai
bash runpod/fashn_vton/bootstrap.sh
```

The script stops on the first real error. It writes timestamped setup logs and status events below `/workspace/fashn-vton-eval/logs`. It can be rerun after a network interruption: pip and Hugging Face use persistent caches, while source/checkpoint revision and hashes are rechecked. Do not delete the venv, change pins, or run broad upgrades to “fix” an error.

### 3. Run only the official example

```bash
source /workspace/fashn-vton-eval/activate.sh

python /workspace/virtual-tryon-ai/runpod/fashn_vton/run_evaluation.py \
  --weights-dir /workspace/fashn-vton-eval/weights \
  --source-dir /workspace/fashn-vton-eval/source-7c0f10af \
  --person-image /workspace/fashn-vton-eval/source-7c0f10af/examples/data/model.webp \
  --garment-image /workspace/fashn-vton-eval/source-7c0f10af/examples/data/garment.webp \
  --category tops \
  --garment-photo-type model \
  --output-root /workspace/fashn-vton-eval/runs \
  --run-label official-smoke
```

Open the run folder's `result.png`. Do not call the model successful merely because setup or loading passed. Success requires a real saved output and human review.

### 4. Run the authorized private pair only after the official output passes

Use the RunPod file browser or a secure transfer method to place the files at these exact paths:

```text
/workspace/fashn-vton-eval/private-inputs/person.png.jpg
/workspace/fashn-vton-eval/private-inputs/garment.jpg.jpg
```

Then protect and run them:

```bash
chmod 700 /workspace/fashn-vton-eval/private-inputs
chmod 600 /workspace/fashn-vton-eval/private-inputs/person.png.jpg
chmod 600 /workspace/fashn-vton-eval/private-inputs/garment.jpg.jpg

source /workspace/fashn-vton-eval/activate.sh

python /workspace/virtual-tryon-ai/runpod/fashn_vton/run_evaluation.py \
  --weights-dir /workspace/fashn-vton-eval/weights \
  --source-dir /workspace/fashn-vton-eval/source-7c0f10af \
  --person-image /workspace/fashn-vton-eval/private-inputs/person.png.jpg \
  --garment-image /workspace/fashn-vton-eval/private-inputs/garment.jpg.jpg \
  --category tops \
  --garment-photo-type flat-lay \
  --output-root /workspace/fashn-vton-eval/runs \
  --run-label private-orange-shirt
```

`flat-lay` is the closest official mode for the product-style orange-shirt photograph. The visible hanger and another person's hand/arm violate the ideal clean flat-lay assumption and may reduce quality. This is an input-quality uncertainty, not a reason to alter the official pipeline or claim failure in advance.

Each run creates a unique directory and sibling ZIP containing the generated image, hashes and paths for the inputs, configuration, versions, timing, PyTorch peak memory, whole-GPU peak memory, status events, and any exact traceback. It does not copy the private source images into the ZIP.

## Failure, recovery, and shutdown

- **Installation/download failure:** stop at the first exception. Preserve the timestamped log. A network interruption may be resumed by rerunning `bootstrap.sh`; a dependency, hash, CUDA-provider, BF16, or source-revision error must be reviewed before any retry.
- **Inference failure:** do not retry and do not reinstall. Download the failed run ZIP, which contains `error.txt`, metrics, configuration, and logs, then stop the Pod.
- **Connection loss:** reconnect and inspect the latest `status.jsonl`. A saved `checkpointed` event means `result.png` was written; `completed` means final metrics were written. Never overwrite the existing run directory.
- **Successful run:** download the run ZIP and visually review `result.png`. Keep original and private inputs outside Git.
- **Stop billing:** in the RunPod console expand the Pod, click the square **Stop** button, confirm, and wait until its state is **Stopped**. This releases GPU compute. Do not use **Terminate** until artifacts are downloaded and the network-volume attachment has been confirmed. The 50 GB network volume persists independently and continues its storage charge.

## What was validated offline

- Reviewed the official repository metadata, downloader, CLI example, full pipeline, parser package, model cards, licenses, and RunPod storage/stop documentation.
- Pinned exact source and checkpoint revisions and published SHA-256 values.
- Prepared fail-fast preflight, isolated bootstrap, pinned asset downloader, environment verifier, and measured inference wrapper without changing official model code.
- Locally validated JSON, Python syntax, shell syntax, command construction, path separation, and repository privacy guards.

## What remains unverified

- The exact base image, Python availability, driver, mount, and free space on the user's existing Pod.
- Real installation resolution, ONNX Runtime CUDA provider startup, checkpoint download, and BF16 operation on that Pod.
- Real model load time, inference time, peak memory, and output quality.
- Whether the orange-shirt hand/hanger materially harms the private output.
- Commercial suitability, because the required parser's NVIDIA license is non-commercial; legal review or another permitted component is required before product integration.

**Prepared milestone conclusion:** ready for a separately approved, one-Pod, fail-fast official smoke test. No claim of successful inference has been made.
