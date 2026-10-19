#!/usr/bin/env python3
"""Measured wrapper around the unmodified official FASHN VTON pipeline.

The wrapper adds evidence capture only: the generation path is TryOnPipeline at
the pinned upstream source revision. It never copies private input images into
Git and never retries a failed model run.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata as metadata
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


class Tee:
    def __init__(self, *streams: Any):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


class GpuMemorySampler:
    """Sample whole-device memory so ONNX Runtime allocations are included."""

    def __init__(self, interval_seconds: float = 0.1):
        self.interval_seconds = interval_seconds
        self.samples_mib: list[float] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                output = subprocess.run(
                    [
                        "nvidia-smi",
                        "--id=0",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                self.samples_mib.append(float(output.splitlines()[0]))
            except Exception as exc:  # The run remains valid; metrics record the sampler failure.
                self.error = repr(exc)
                return
            self._stop.wait(self.interval_seconds)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    @property
    def peak_mib(self) -> float | None:
        return max(self.samples_mib) if self.samples_mib else None


def git_revision(source_dir: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(source_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def archive_run(run_dir: Path) -> Path:
    archive_base = run_dir.parent / run_dir.name
    archive_path = Path(shutil.make_archive(str(archive_base), "zip", root_dir=run_dir))
    return archive_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--person-image", type=Path, required=True)
    parser.add_argument("--garment-image", type=Path, required=True)
    parser.add_argument("--category", choices=["tops", "bottoms", "one-pieces"], required=True)
    parser.add_argument("--garment-photo-type", choices=["model", "flat-lay"], default="model")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--num-timesteps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for path, label in [
        (args.weights_dir, "weights directory"),
        (args.source_dir, "source directory"),
        (args.person_image, "person image"),
        (args.garment_image, "garment image"),
    ]:
        if not path.exists():
            parser.error(f"{label} does not exist: {path}")

    expected_revision = "7c0f10af3f91ad4048fe9729c470a13ef905d25a"
    actual_revision = git_revision(args.source_dir.resolve())
    if actual_revision != expected_revision:
        parser.error(f"source revision is {actual_revision}; expected {expected_revision}")

    run_id = f"{args.run_label}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = (args.output_root / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    status_path = run_dir / "status.jsonl"
    log_path = run_dir / "run.log"
    metrics_path = run_dir / "metrics.json"

    def status(state: str, next_action: str) -> None:
        event = {
            "utc": utc_now(),
            "run_id": run_id,
            "candidate": "fashn-vton-1.5",
            "status": state,
            "next_action": next_action,
        }
        with status_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
        print(json.dumps(event, sort_keys=True), flush=True)

    config = {
        "run_id": run_id,
        "source_revision": actual_revision,
        "person_image": {
            "path": str(args.person_image.resolve()),
            "sha256": sha256_file(args.person_image),
        },
        "garment_image": {
            "path": str(args.garment_image.resolve()),
            "sha256": sha256_file(args.garment_image),
        },
        "category": args.category,
        "garment_photo_type": args.garment_photo_type,
        "num_samples": 1,
        "num_timesteps": args.num_timesteps,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "segmentation_free": True,
        "device": "cuda:0",
    }
    atomic_json(run_dir / "config.json", config)

    # The pinned parser snapshot was downloaded during bootstrap. Do not allow a
    # later inference run to silently fetch a different revision.
    eval_root = Path(os.environ.get("FASHN_EVAL_ROOT", "/workspace/fashn-vton-eval"))
    os.environ.setdefault("HF_HOME", str(eval_root / "cache" / "huggingface"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    metrics: dict[str, Any] = {
        "run_id": run_id,
        "started_utc": utc_now(),
        "completed": False,
        "model_load_seconds": None,
        "inference_seconds": None,
        "end_to_end_seconds": None,
        "peak_nvidia_smi_used_mib": None,
        "model_load_torch_peak_allocated_mib": None,
        "model_load_torch_peak_reserved_mib": None,
        "inference_torch_peak_allocated_mib": None,
        "inference_torch_peak_reserved_mib": None,
    }
    sampler = GpuMemorySampler()
    started = time.perf_counter()

    with log_path.open("a", encoding="utf-8") as log_handle:
        with contextlib.redirect_stdout(Tee(sys.__stdout__, log_handle)), contextlib.redirect_stderr(
            Tee(sys.__stderr__, log_handle)
        ):
            status("queued", "Load the pinned official pipeline once.")
            sampler.start()
            try:
                import torch
                from PIL import Image
                from fashn_vton import TryOnPipeline

                environment = {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "torchvision": metadata.version("torchvision"),
                    "onnxruntime_gpu": metadata.version("onnxruntime-gpu"),
                    "transformers": metadata.version("transformers"),
                    "fashn_human_parser": metadata.version("fashn-human-parser"),
                    "fashn_vton": metadata.version("fashn-vton"),
                    "cuda_runtime": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(0),
                    "vram_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1),
                    "bf16_supported": torch.cuda.is_bf16_supported(),
                }
                atomic_json(run_dir / "environment.json", environment)
                if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                    raise RuntimeError("CUDA with BF16 support is required")

                status("started", "Measure model loading; stop immediately on an error.")
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                load_started = time.perf_counter()
                pipeline = TryOnPipeline(weights_dir=str(args.weights_dir.resolve()), device="cuda:0")
                torch.cuda.synchronize()
                metrics["model_load_seconds"] = round(time.perf_counter() - load_started, 3)
                metrics["model_load_torch_peak_allocated_mib"] = round(
                    torch.cuda.max_memory_allocated() / (1024**2), 1
                )
                metrics["model_load_torch_peak_reserved_mib"] = round(
                    torch.cuda.max_memory_reserved() / (1024**2), 1
                )
                if pipeline.inference_dtype != torch.bfloat16:
                    raise RuntimeError(f"Expected BF16 pipeline, got {pipeline.inference_dtype}")

                with Image.open(args.person_image) as image:
                    person = image.convert("RGB")
                with Image.open(args.garment_image) as image:
                    garment = image.convert("RGB")

                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                inference_started = time.perf_counter()
                result = pipeline(
                    person_image=person,
                    garment_image=garment,
                    category=args.category,
                    garment_photo_type=args.garment_photo_type,
                    num_samples=1,
                    num_timesteps=args.num_timesteps,
                    guidance_scale=args.guidance_scale,
                    seed=args.seed,
                    segmentation_free=True,
                )
                torch.cuda.synchronize()
                metrics["inference_seconds"] = round(time.perf_counter() - inference_started, 3)
                metrics["inference_torch_peak_allocated_mib"] = round(
                    torch.cuda.max_memory_allocated() / (1024**2), 1
                )
                metrics["inference_torch_peak_reserved_mib"] = round(
                    torch.cuda.max_memory_reserved() / (1024**2), 1
                )

                if len(result.images) != 1:
                    raise RuntimeError(f"Expected one output image, got {len(result.images)}")
                output_path = run_dir / "result.png"
                result.images[0].save(output_path)
                metrics["output"] = {
                    "path": str(output_path),
                    "sha256": sha256_file(output_path),
                    "width": result.images[0].width,
                    "height": result.images[0].height,
                }
                status("checkpointed", "Result saved; finalize metrics and archive without copying inputs.")
                metrics["completed"] = True
                metrics["completed_utc"] = utc_now()
                status("completed", "Review result.png before making any quality claim.")
            except BaseException as exc:
                error_text = traceback.format_exc()
                (run_dir / "error.txt").write_text(error_text, encoding="utf-8")
                metrics["error_type"] = type(exc).__name__
                metrics["error"] = str(exc)
                metrics["failed_utc"] = utc_now()
                status("failed", "Stop; inspect error.txt and do not reinstall or retry blindly.")
                raise
            finally:
                sampler.stop()
                metrics["peak_nvidia_smi_used_mib"] = sampler.peak_mib
                metrics["gpu_sampler_error"] = sampler.error
                metrics["end_to_end_seconds"] = round(time.perf_counter() - started, 3)
                atomic_json(metrics_path, metrics)
                archive_path = archive_run(run_dir)
                print(f"Artifacts: {archive_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
