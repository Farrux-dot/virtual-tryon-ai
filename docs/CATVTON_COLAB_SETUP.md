# CatVTON Colab T4: diagnostic setup and first-test guide

Updated 2026-10-15. This revision diagnoses setup; it does not run inference. Earlier screenshots confirmed imports, downloads and FP16 loading, not image generation. The revised notebook is locally validated, not Colab/GPU-validated. See [earlier observations](CATVTON_T4_FIRST_TEST.md) and the unchanged [evaluation plan](MODEL_EVALUATION_PLAN.md).

## Findings: warnings are not automatically the crash cause

The old installer called `os.kill(os.getpid(), signal.SIGKILL)` after writing its marker. This intentionally killed Python and could produce Colab's generic crash notification. It is now removed. Installation ends normally and requests a manual restart, which step 3 verifies.

The user reports two crashes and dependency-conflict logs. **Raw runtime logs and complete conflicting-package lines are not present in the repository or supplied screenshots.** We cannot attribute both crashes to that intentional restart, pip, RAM or VRAM. A kernel-restarted message confirms a restart, not its cause. A missing marker after reconnect is consistent with lost/replaced temporary storage, but does not identify why it was lost.

| Possible cause | Evidence needed | Current assessment / new checks |
|---|---|---|
| Installation-time restart | Restart immediately after old install-finished message and marker | Explicit SIGKILL existed; removed. New installer never kills Python. |
| System RAM exhaustion | Low available RAM, rising cgroup oom_kill count, or explicit RAM/OOM runtime log | Plausible during loading: upstream loads weights before converting/moving them to GPU FP16. Crash-time RAM was not supplied. Record host RAM, process RSS/high-water mark and cgroup usage/limits/events. |
| GPU VRAM exhaustion | CUDA OOM traceback or device memory saturation | Earlier load peak 1.78 GiB allocated / 1.82 GiB reserved is not an inference peak. Record device-wide memory plus PyTorch peaks. |
| Native-library incompatibility | NumPy ABI error, missing Torchvision operator, segfault or CUDA error | Possible with mismatched compiled extensions or libraries replaced in a live process. Require restart and a child-process native/import probe. |
| Connection/session loss | Connecting indicator, runtime logs, actual kernel liveness | Browser disconnection is not proof of model or memory failure. |
| Manual mask waiting | Person image with Undo / Finish mask controls | Expected wait for clicks, not inference. Scroll below the code and finish the mask. |

Linux exit -9 means SIGKILL, **not necessarily OOM**; -11 suggests segmentation fault. A hard kill cannot execute Python's exception handler. A stage left at started narrows down where execution stopped, not why. Five-second samples can miss spikes; cgroup counters may be unavailable/reset. Host-wide available RAM may exceed the container allowance.

## Which warnings affect CatVTON?

Follow-up evidence: the runtime lists cryptography 49.0.0 in `/usr/local/lib/python3.12/dist-packages` and the older 3.4.8 system distribution in `/usr/lib/python3/dist-packages`. `metadata.version("cryptography")` selects 49.0.0. The earlier audit overwrote the selected distribution with the later-enumerated system copy, producing a false google-auth blocker. It now uses `metadata.distribution(name)` for each package, consistent with Python's metadata selection, not the last or highest version. No system package is removed or upgraded. This checks selected metadata, not an already-loaded module's provenance. The user separately installed Jedi 0.19.2 to resolve the genuine missing-IPython-dependency finding.

Read a conflict as **package A requires B, but C is installed**. Package A owns the requirement. A version can be valid for CatVTON and invalid for a different application.

| Package | Relevance and decision |
|---|---|
| NumPy 1.26.4 | Direct image-array and Torch bridge dependency. Retain the previously import-tested pin. An unused library demanding NumPy 2 is not itself a CatVTON failure. ABI errors in an imported extension are blockers. |
| SciPy 1.13.1 | Compatibility pin for scientific/scheduler/optional paths, not an explicit top-level CatVTON manual-mask pipeline import. Retain the existing NumPy/SciPy pair and test a SciPy operation. Check actual active requirements, not every optional extra in an upstream dependency table. |
| tqdm 4.66.4 | Direct progress-bar dependency. Retain. Another package asking for a newer version is outside this test only if that owner is unused. No evidence connects this version warning to kernel death. |
| huggingface-hub 0.34.4 | Direct checkpoint dependency. Fits Transformers 4.46.3's >=0.23.2,<1.0 and PEFT 0.17.1's >=0.25.0. Do not upgrade blindly to Hub 1.x. |
| Accelerate 0.31.0 / PEFT 0.17.1 | Confirmed CatVTON-chain import error: PEFT imports clear_device_cache, missing in Accelerate 0.31.0. Retain the already successful Accelerate 0.34.2 correction. Metadata alone missed this API mismatch. |
| Torch / Torchvision / CUDA | Direct compiled dependencies. Keep the matched CUDA 12.1 wheel pair and test CPU/CUDA Torchvision operators, NumPy interop and tiny FP16 GPU arithmetic. |
| JAX, TensorFlow, OpenCV, datasets, Gradio, torchaudio, etc., if named in actual logs | Not used by this PyTorch manual-mask workflow. These are examples, not confirmed log entries. Leave installed libraries alone; do not upgrade/uninstall everything. Optional imports can still make an apparently unrelated library relevant. |
| IPython, ipykernel, google-colab and their dependencies | Notebook infrastructure; conflicts in their declared graph are blockers too. |

The notebook saves before/after/post-restart **pip check**, full freeze records and installation reports. It computes dependency graphs from installed metadata, including environment markers and requested extras. Core and notebook-infrastructure conflicts block progress. Other conflicts are labeled **outside the declared graph**, not automatically harmless. Review them before setting `ACKNOWLEDGE_NON_CORE_CONFLICTS=True` in step 3.

[pip check](https://pip.pypa.io/en/stable/cli/pip_check/) tests declared requirements, not native ABI or API behavior. Optional imports may be outside that graph. Therefore the subsequent child process tests real imports and native operations. Even a passing probe is not proof of inference success.

## Minimal controlled package setup

Use **Colab runtime 2026.07, Python 3.12, Tesla T4**. The first cell now gives readable errors for Python 3.13 or missing NVIDIA tools. Do not install NVIDIA drivers inside Colab.

| Components | Pins |
|---|---|
| torch / torchvision | 2.4.0+cu121 / 0.19.0+cu121 from the official PyTorch CUDA 12.1 wheel index |
| accelerate / diffusers / transformers | 0.34.2 / 0.31.0 / 4.46.3 |
| huggingface-hub / peft | 0.34.4 / 0.17.1 |
| numpy / scipy | 1.26.4 / 1.13.1 |
| pillow / tqdm / safetensors | 10.3.0 / 4.66.4 / 0.4.5 |

Changes are deliberately small: retain earlier import-tested pins; remove the unused Matplotlib pin; disable TensorFlow/Flax discovery for this PyTorch-only notebook. No automatic masker, Gradio server, training extras, xformers or compilation toolchain is installed. PEFT supports Diffusers imports here, not training. Existing optional packages are not automatically removed.

Pip uses constraints, binary wheels only and only-if-needed resolution. No blanket upgrade or --no-deps bypass. A missing wheel or resolver failure stops installation. CatVTON is pinned to commit `7818397f25613beedb3d861a34769f607cfcf3b1`; a dirty checkout is not overwritten.

This is a **minimal change to the shared Colab environment**, not complete isolation or a hash-locked distribution. Installing into a virtual environment without changing how the notebook executes would put packages in the wrong interpreter. If shared conflicts genuinely block the workflow, a separate isolated runner needs deliberate design.

A versioned marker records the source SHA, direct pins and installing process. `catvton-resolved.txt` captures exact versions in the resolved CatVTON graph; full `pip freeze --all` and install reports capture the remaining environment. The resolved file can inform a reviewed replay lock, but is not automatically applied, hash-locked or proven portable. Transitive resolution and preinstalled optional packages can still vary.

## Beginner execution: stop after diagnostics

1. Upload the revised notebook. Do not use Run all. Save existing outputs before changing a runtime.
2. Choose **Runtime → Change runtime type → T4 GPU → Runtime Version 2026.07**. Google documents Python 3.12 for that version and 2–3 minutes to start a past runtime.
3. Run step 1. Python and T4 checks must pass.
4. Run step 2 once. Pip logs/reports are saved, including on installation failure. The code requires a conservative 15 GiB free-disk margin for setup.
5. When it prints **RESTART REQUIRED**, choose **Runtime → Restart session** once. Do **not** select Disconnect and delete runtime: that removes temporary files/packages. An unexpected crash is no longer intentional.
6. Rerun steps 1–2. Matching marker, source and pins skip installation. Run step 3; it refuses to continue in the process that installed packages.
7. Stop on core/infrastructure conflicts. Review outside-graph conflicts before acknowledging them; do not acknowledge an unexplained error merely to proceed.
8. Step 3 tests imports and tiny native operations, **not full model inference**. Use the **Download diagnostics** cell immediately below it and stop for this investigation.

### Later stages, only when resuming the approved single-image experiment

- **4, download:** wait for checkpoint-path checks. Several GB may download. Missing HF_TOKEN can be a nonfatal warning for public models; never paste credentials into cells.
- **5, load:** FP16, no native BF16/TF32/compilation. A guard prevents a second pipeline from coexisting with the first on rerun. Checks for 4 GiB available system RAM and 8 GiB free VRAM are conservative margins, **not measured minimums or fit guarantees**. Export diagnostics again after loading.
- **6, upload:** one person photo first, one garment second. Labeled previews require typing YES to confirm roles. A new upload invalidates the old mask. Dimensions are checked before image conversion.
- **7, mask:** draw on the person, not the standalone garment. Exclude face, hair and hands. This cell waits for Finish mask, not GPU computation.
- **8, inference:** `RUN_SINGLE_INFERENCE=False` by default. Keep it disabled during this investigation. A separately resumed authorized test remains FP16, batch 1, 768×1024, seed 555, 50 steps, guidance 2.5. Elapsed time on failure and traceback are saved.
- **9, export:** download the result ZIP and updated diagnostic ZIP before leaving.

No Colab environment was remotely changed by this repository revision.

## Memory, recovery and durable evidence

### No-click mask for the supplied first-test photograph

`notebooks/preset_person_mask_cell.py` is a complete replacement code cell for step 7, specific to the supplied 2994x4491 person photo. Copy the entire file into one Colab code cell after step 6 (or after the existing step 7) and run it. It creates `mask_image` directly; do not rerun the interactive step 7 afterward, as that would replace this mask. No installation, model loading, inference or restart is required.

The trace is hand-authored vector geometry, not an automatic segmenter or generated try-on. It follows the visible shirt boundary, including sleeve cuffs and hand occlusions. It uses the pinned upstream integer center crop and a binary 768x1024 mask without wide blur onto exposed skin. The code checks source dimensions and decoded-pixel SHA256 plus alignment with `person_image` before changing anything. If the image was recompressed, re-edited or decoded differently, the strict check can stop; do not remove it blindly. This trace is not reusable for other people/photos.

The previous mask is retained in `previous_mask_image`. The new PNG and polygon provenance JSON are saved beside the temporary inputs; provenance is also added to diagnostics when available. The blue overlay is a mask visualization, not a clothing result. The existing inference code's `manual_polygon` method remains accurate; the additional JSON identifies this specific assistant-authored trace. Local previews/mask artifacts stay outside the repository; no input photographs are added to Git. Inference quality remains untested.

Diagnostics live at `/content/catvton_diagnostics/<diagnostic-session-id>/`: UTC stage events, kernel identity, memory samples, pip logs/reports/freeze, dependency audit, native probe output and caught tracebacks. Loading also saves `load-metrics.json`. Each new Python kernel gets a diagnostic ID; the export includes all surviving diagnostic sessions, but no input images or weights.

RAM is the computer's working memory; VRAM is the GPU's separate memory. A multi-GB CPU checkpoint and conversion copies can pressure RAM even with free VRAM. Conversely GPU activations can exhaust VRAM during generation despite low loading memory. PyTorch allocated and reserved values differ from whole-device usage. Keep all measurements.

- **Same-kernel reconnect:** retain objects; skip installation/loading, resume the missing stage.
- **Python restart, same VM:** rerun steps 1–3, then download/load as needed. Cached weights can remain, but image/mask variables do not.
- **New/deleted VM:** /content may be gone; check Python/T4 again before reinstalling. A marker is not a durable backup.
- **Caught error:** download diagnostics before repairs. A failed load can retain memory through traceback references; restart the session before a deliberate retry.
- **Hard kill:** export surviving logs after reconnect. A missing terminal stage event does not prove OOM. If the VM was deleted, only already downloaded logs survive.

Downloads are the explicit durability mechanism. Export after step 3 and after later stages; no automatic Drive mounting or external upload was added. Logs can include system paths/package metadata; review before sharing. This smoke test cannot resume a partially generated image. Durable resumable batches remain separate pilot work.

## Compatibility, licensing and remaining uncertainties

The upstream under-8-GB claim is for BF16, not measured T4 FP16 inference. Prior loading success does not establish latency, image quality or inference fit. Manual masking differs from the official automatic-mask workflow.

CatVTON/base download revisions are recorded. Upstream hardcodes the VAE repository ID without a revision parameter: logging the resolved VAE SHA does not enforce which revision it loads. Base weights use the mirror named upstream; the legacy .bin serialization warning is not proof of a crash or an independent security audit.

CatVTON code/checkpoints/demo are **CC BY-NC-SA 4.0**, not permission for a commercial service. The base has separate CreativeML Open RAIL-M terms. Commercial use needs rights review and suitable permission or another model. No app work is authorized here.

Local tests cover JSON/structural checks, Python compilation, the embedded child probe, mocked dependency traversal and restart/install guard behavior. Full nbformat schema validation, actual Colab resolution/native execution, crash root causes and model inference remain unverified.

Validation: run `python -B -m unittest discover -s tests -v` with Python 3.12. Tests compile all 10 code cells and the embedded probe, and cover core/outside-graph conflict classification, failure logging, double-load prevention, the default-disabled inference gate and duplicate distribution selection. They perform no pip installation, network request or GPU operation. The duplicate regression checks both path orders, ensuring that Python's selected distribution wins even when it is older; it does not simply pick the highest version.

## Primary sources

- [Pinned pipeline](https://github.com/Zheng-Chong/CatVTON/blob/7818397f25613beedb3d861a34769f607cfcf3b1/model/pipeline.py), [requirements](https://github.com/Zheng-Chong/CatVTON/blob/7818397f25613beedb3d861a34769f607cfcf3b1/requirements.txt): imports, loading order, original baseline.
- [Transformers 4.46.3 setup](https://github.com/huggingface/transformers/blob/v4.46.3/setup.py), [Diffusers 0.31.0 setup](https://github.com/huggingface/diffusers/blob/v0.31.0/setup.py), [PEFT 0.17.1 setup](https://github.com/huggingface/peft/blob/v0.17.1/setup.py): required dependencies versus optional extras.
- [PEFT clear_device_cache import](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/utils/loftq_utils.py), [Accelerate 0.34.2 implementation](https://github.com/huggingface/accelerate/blob/v0.34.2/src/accelerate/utils/memory.py).
- [NumPy ABI troubleshooting](https://numpy.org/doc/stable/user/troubleshooting-importerror.html), [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html), [Colab runtime lifetime/reset FAQ](https://research.google.com/colaboratory/faq.html).
- [CatVTON license](https://github.com/Zheng-Chong/CatVTON/blob/edited/LICENSE), [CatVTON model card](https://huggingface.co/zhengchong/CatVTON), [base model card](https://huggingface.co/booksforcharlie/stable-diffusion-inpainting).

## Change log

2026-10-15 mask follow-up: added a no-click, photo-specific vector-mask cell and four offline tests covering crop alignment, binary output, protected skin landmarks and rejection of a different photo. No model configuration or inference gate changed.

2026-10-15 follow-up: corrected duplicate-distribution selection in step 3 after the user's cryptography evidence; added a path-order regression test. Core pins, install marker and restart rules are unchanged; no reinstallation is needed for this audit correction.

2026-10-15: removed intentional SIGKILL; added versioned setup/restart gates, pip checks/reports, dependency-owner audit, child native probe, stage and memory logs, diagnostic export, double-load prevention, image-role confirmation, and default inference disablement. Removed unused Matplotlib pin; retained the working core pins. AGENTS.md, MODEL_EVALUATION_PLAN.md and earlier execution observations were not changed.
