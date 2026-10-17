"""Validate installed pins and source identity; no model weights or GPU required."""
import importlib.metadata as metadata
import json
import subprocess
import sys
from pathlib import Path


def pins(path):
    return dict(line.split("==", 1) for line in Path(path).read_text().splitlines()
                if line.strip() and not line.startswith("#"))


def verify(root):
    from packaging.version import Version
    for name, wanted in pins(root / "requirements.lock").items():
        actual = metadata.version(name)
        if Version(actual).public != Version(wanted).public:
            raise RuntimeError(f"Dependency drift: {name} {actual}, expected {wanted}")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    manifest = json.loads((root / "manifest.json").read_text())
    for name in ("catvton", "detectron2"):
        source = Path("/opt") / name
        sha = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if sha != manifest["sources"][name]["revision"]:
            raise RuntimeError(f"Source revision mismatch: {name}")
        # Ignore untracked build products, but never allow edits to upstream code.
        subprocess.run(["git", "-C", str(source), "diff", "--exit-code", "HEAD"], check=True)
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError(f"Unexpected base-image Python: {sys.version}")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
