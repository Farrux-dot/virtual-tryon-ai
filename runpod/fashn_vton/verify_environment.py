#!/usr/bin/env python3
"""Fail-fast environment and asset checks for the prepared RunPod runtime."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("manifest.json"),
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    runtime = manifest["runtime"]

    require(platform.system() == "Linux", f"Expected Linux, found {platform.system()}")
    require(
        sys.version_info[:2] == (3, 11),
        f"Expected Python 3.11, found {platform.python_version()}",
    )

    import numpy as np
    import onnxruntime as ort
    import torch
    import torchvision

    require(torch.__version__.startswith("2.4.1+cu124"), f"Unexpected torch: {torch.__version__}")
    require(
        torchvision.__version__.startswith("0.19.1+cu124"),
        f"Unexpected torchvision: {torchvision.__version__}",
    )
    require(np.__version__ == "1.26.4", f"Unexpected NumPy: {np.__version__}")
    require(torch.cuda.is_available(), "PyTorch cannot see a CUDA GPU")
    require(torch.cuda.is_bf16_supported(), "The selected GPU/runtime does not support BF16")
    require(
        "CUDAExecutionProvider" in ort.get_available_providers(),
        f"ONNX Runtime CUDA provider unavailable: {ort.get_available_providers()}",
    )

    gpu_name = torch.cuda.get_device_name(0)
    total_mib = torch.cuda.get_device_properties(0).total_memory / (1024**2)
    require("4090" in gpu_name, f"Expected an RTX 4090, found {gpu_name}")
    require(
        total_mib >= runtime["minimum_vram_mib"],
        f"Expected at least {runtime['minimum_vram_mib']} MiB VRAM, found {total_mib:.0f}",
    )

    # A real BF16 GPU operation catches driver/runtime mismatches before model loading.
    left = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    right = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    result = left @ right
    torch.cuda.synchronize()
    require(torch.isfinite(result.float()).all().item(), "BF16 smoke calculation produced non-finite values")
    del left, right, result
    torch.cuda.empty_cache()

    versions = {
        name: metadata.version(name)
        for name in [
            "fashn-vton",
            "fashn-human-parser",
            "huggingface-hub",
            "onnxruntime-gpu",
            "opencv-python",
            "Pillow",
            "safetensors",
            "transformers",
        ]
    }

    if args.weights_dir:
        weights_dir = args.weights_dir.resolve()
        for group_name in ("tryon", "dwpose"):
            group = manifest["checkpoints"][group_name]
            for filename, file_info in group["files"].items():
                path = weights_dir / ("dwpose" if group_name == "dwpose" else "") / filename
                require(path.is_file(), f"Missing checkpoint: {path}")
                require(
                    sha256_file(path) == file_info["sha256"],
                    f"Checkpoint hash mismatch: {path}",
                )

    nvidia_smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "cuda_runtime": torch.version.cuda,
                "gpu": gpu_name,
                "vram_mib": round(total_mib, 1),
                "bf16": True,
                "onnxruntime_providers": ort.get_available_providers(),
                "nvidia_smi": nvidia_smi,
                "versions": versions,
                "weights_verified": bool(args.weights_dir),
            },
            indent=2,
            sort_keys=True,
        )
    )
    print("[completed] environment verification passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
