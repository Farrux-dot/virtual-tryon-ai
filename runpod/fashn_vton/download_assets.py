#!/usr/bin/env python3
"""Download the exact public FASHN VTON assets declared in manifest.json.

This is intentionally separate from inference. It preserves the official model
implementation while adding revision pins and SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required asset is missing: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}\nexpected: {expected_sha256}\nactual:   {actual}"
        )
    print(f"[verified] {path} sha256={actual}", flush=True)


def cache_main_ref(snapshot_path: Path, expected_revision: str) -> None:
    """Point the parser's default `main` lookup at the pinned cached snapshot.

    The upstream TryOnPipeline constructs FashnHumanParser without a revision
    argument. Writing this standard Hugging Face cache ref lets the unmodified
    official pipeline resolve the pinned snapshot while offline.
    """
    if snapshot_path.name != expected_revision:
        raise RuntimeError(
            f"Unexpected parser snapshot: {snapshot_path.name}; expected {expected_revision}"
        )
    storage_folder = snapshot_path.parents[1]
    refs_dir = storage_folder / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "main").write_text(expected_revision + "\n", encoding="utf-8")
    print(f"[checkpointed] parser cache ref: {refs_dir / 'main'}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("manifest.json"),
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    checkpoints = manifest["checkpoints"]
    weights_dir = args.weights_dir.resolve()
    dwpose_dir = weights_dir / "dwpose"
    weights_dir.mkdir(parents=True, exist_ok=True)
    dwpose_dir.mkdir(parents=True, exist_ok=True)

    # Import only after argument parsing so `--help` works in offline local checks.
    from huggingface_hub import hf_hub_download, snapshot_download

    tryon = checkpoints["tryon"]
    print("[started] downloading pinned TryOnModel", flush=True)
    tryon_path = Path(
        hf_hub_download(
            repo_id=tryon["repository"],
            revision=tryon["revision"],
            filename="model.safetensors",
            local_dir=weights_dir,
        )
    )
    verify(tryon_path, tryon["files"]["model.safetensors"]["sha256"])

    dwpose = checkpoints["dwpose"]
    print("[started] downloading pinned DWPose assets", flush=True)
    for filename, metadata in dwpose["files"].items():
        path = Path(
            hf_hub_download(
                repo_id=dwpose["repository"],
                revision=dwpose["revision"],
                filename=filename,
                local_dir=dwpose_dir,
            )
        )
        verify(path, metadata["sha256"])

    human_parser = checkpoints["human_parser"]
    print("[started] downloading pinned FASHN Human Parser snapshot", flush=True)
    snapshot_path = Path(
        snapshot_download(
            repo_id=human_parser["repository"],
            revision=human_parser["revision"],
        )
    )
    verify(
        snapshot_path / "model.safetensors",
        human_parser["files"]["model.safetensors"]["sha256"],
    )
    cache_main_ref(snapshot_path, human_parser["revision"])

    shutil.copy2(args.manifest, weights_dir / "assets-manifest.json")
    print(f"[completed] verified assets in {weights_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

