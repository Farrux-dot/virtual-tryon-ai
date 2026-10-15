# CatVTON T4 first single-image test: execution record

Date: 2026-10-15. Status: imports, checkpoint download, and model loading completed; image inference pending. The user approved one single-image test on their existing Colab T4. Evidence below comes from user-provided Colab screenshots, not an independently executed GPU run. No inference run ID has been assigned yet; the notebook assigns it when inference starts.

## Observed setup

| Item | Observed value |
|---|---|
| GPU | Tesla T4, compute capability 7.5 |
| Total GPU memory | 14.56 GiB |
| PyTorch / bundled CUDA | 2.4.0+cu121 / 12.1 |
| Native BF16 | False |
| Accelerate | 0.34.2 |
| Diffusers / Transformers | 0.31.0 / 4.46.3 |
| Hugging Face Hub | 0.34.4 |
| NumPy / Pillow | 1.26.4 / 10.3.0 |
| CatVTON imports | Passed |
| Download checkpoint-path checks | Passed |
| Free GPU memory before loading | 14.46 GiB |
| Model load time | 5.86 seconds |
| Load peak GPU memory, allocated / reserved | 1.78 / 1.82 GiB |

These are loading measurements, not inference latency or inference peak memory. Rounded screenshot values will be superseded by the notebook's saved metrics where available.

## Configuration for the approved inference

Prepared notebook configuration: official CatVTON commit `7818397f25613beedb3d861a34769f607cfcf3b1`, mix-48k-1024 attention checkpoint, `booksforcharlie/stable-diffusion-inpainting` base, `stabilityai/sd-vae-ft-mse` VAE, FP16, TF32 disabled, 768x1024, one image, seed 555, 50 steps, guidance 2.5, and manual polygon mask. The private smoke-test notebook disables the safety checker. Exact model snapshot revisions will be retained in `metrics.json`; the VAE revision enforcement limitation is described in the setup guide.

## Setup errors and warnings retained

- Python-version guard initially stopped installation. Guidance was corrected to select Colab's 2026.07 Python 3.12 runtime.
- The install cell's intentional Python termination produced a generic session-crashed message. The user confirmed the installation-complete marker existed afterward.
- The original BF16 assertion incorrectly included emulation. Both capability calls were corrected to use `including_emulation=False`; the later check reported native BF16 False.
- PEFT 0.17.1 could not import `clear_device_cache` from Accelerate 0.31.0. Accelerate was pinned to 0.34.2; the later CatVTON import check passed.
- Hugging Face warned that `HF_TOKEN` was absent. Public checkpoint downloads nevertheless completed; no credential was required for these downloads.
- Diffusers warned that it was falling back to unsafe serialization for the base checkpoint. The downloaded UNet checkpoint was `unet/diffusion_pytorch_model.bin`; loading continued and returned the measurements above. This records the legacy checkpoint-format warning, not a security audit of the mirror or weights.

## Remaining evidence

Upload one authorized person photo and one garment image, review the manual mask, and execute the inference cell once. Save the result ZIP before the runtime is lost. Record its run ID, actual configuration and revisions, inference elapsed time, allocated/reserved memory peaks, errors, and visual observations from `metrics.json` and the generated result. Do not infer visual quality, repeatability, or full-pilot compatibility from successful loading alone.
