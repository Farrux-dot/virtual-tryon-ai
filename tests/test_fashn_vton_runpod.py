import ast
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / "runpod" / "fashn_vton"


class FashnVtonRunpodPreparationTests(unittest.TestCase):
    def test_python_helpers_parse(self):
        for name in ("download_assets.py", "verify_environment.py", "run_evaluation.py"):
            source = (SUPPORT / name).read_text(encoding="utf-8")
            ast.parse(source, filename=name)

    def test_manifest_has_immutable_revisions_and_hashes(self):
        manifest = json.loads((SUPPORT / "manifest.json").read_text(encoding="utf-8"))
        self.assertRegex(manifest["source"]["revision"], r"^[0-9a-f]{40}$")
        for checkpoint in manifest["checkpoints"].values():
            self.assertRegex(checkpoint["revision"], r"^[0-9a-f]{40}$")
            for file_info in checkpoint["files"].values():
                self.assertRegex(file_info["sha256"], r"^[0-9a-f]{64}$")

    def test_top_level_runtime_requirements_are_exact(self):
        lines = [
            line.strip()
            for line in (SUPPORT / "requirements.runtime.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertGreaterEqual(len(lines), 10)
        for line in lines:
            self.assertRegex(line, r"^[A-Za-z0-9_.-]+==[^=<>!~]+$")

    def test_bootstrap_is_pinned_and_persistent(self):
        script = (SUPPORT / "bootstrap.sh").read_text(encoding="utf-8")
        self.assertIn("/workspace/fashn-vton-eval", script)
        self.assertIn("torch==2.4.1", script)
        self.assertIn("torchvision==0.19.1", script)
        self.assertIn("7c0f10af3f91ad4048fe9729c470a13ef905d25a", script)
        self.assertNotIn("pip install --upgrade torch", script)

    def test_runner_uses_official_pipeline_and_no_retry_loop(self):
        script = (SUPPORT / "run_evaluation.py").read_text(encoding="utf-8")
        self.assertIn("from fashn_vton import TryOnPipeline", script)
        self.assertIn("segmentation_free=True", script)
        self.assertIn('os.environ["HF_HUB_OFFLINE"] = "1"', script)
        self.assertNotRegex(script, re.compile(r"for\s+attempt\s+in|while\s+attempt"))

    def test_runtime_gitignore_covers_private_and_large_artifacts(self):
        patterns = set((SUPPORT / ".gitignore").read_text(encoding="utf-8").splitlines())
        for required in ("private-inputs/", "weights/", "runs/", "cache/", ".env"):
            self.assertIn(required, patterns)


if __name__ == "__main__":
    unittest.main()
