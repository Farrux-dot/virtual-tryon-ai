"""Offline Docker-wrapper contract tests. These do NOT execute CUDA or CatVTON."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "docker" / "catvton"
spec = importlib.util.spec_from_file_location("runpod_example", SETUP / "run_example.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunpodTests(unittest.TestCase):
    def test_python_syntax(self):
        for filename in ("run_example.py", "verify_lock.py"):
            ast.parse((SETUP / filename).read_text())

    def test_no_action_without_explicit_mode(self):
        with patch.object(sys, "argv", ["run_example.py"]), patch.object(runner, "supervise") as supervise:
            with patch("sys.stdout"):
                runner.main()
            supervise.assert_not_called()

    def test_help_without_ml_imports(self):
        result = subprocess.run([sys.executable, "-B", str(SETUP / "run_example.py"), "--help"],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--execute", result.stdout)

    def test_digest_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weight"
            path.write_bytes(b"example")
            specification = dict(size=7, algorithm="sha256", digest=hashlib.sha256(b"example").hexdigest())
            runner.validate_file(path, specification)
            self.assertEqual(runner.file_digest(path, "git-sha1"),
                             hashlib.sha1(b"blob 7\0example").hexdigest())
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                runner.validate_file(path, specification)
            path.unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing"):
                runner.validate_file(path, specification)

    def test_status_is_durable(self):
        with tempfile.TemporaryDirectory() as folder, patch("sys.stdout"):
            run = Path(folder)
            runner.status(run, "started", "preflight", "inspect logs")
            runner.status(run, "failed", "preflight", "stop")
            self.assertEqual(runner.read_json(run / "status.json")["state"], "failed")
            self.assertEqual(len((run / "events.jsonl").read_text().splitlines()), 2)

    def test_pinned_download_and_offline_vae_binding(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            cache = run / "cache"
            payload = b"synthetic checkpoint, not model weights"
            revision = "a" * 40
            files = {"config.json": dict(size=len(payload), algorithm="sha256", digest=hashlib.sha256(payload).hexdigest())}
            manifest = {"models": {key: dict(repo="example/" + key, revision=revision, files=files)
                                    for key in ("catvton", "base", "vae")}}
            def download(repo_id, filename, revision, cache_dir):
                path = Path(cache_dir) / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                return str(path)
            mock_download = Mock(side_effect=download)
            hub = SimpleNamespace(hf_hub_download=mock_download)
            with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.dict(runner.os.environ, {"HF_HUB_CACHE": str(cache)}), \
                 patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(free=32 * runner.GIB)), patch("sys.stdout"):
                runner.prepare_checkpoints(run, manifest)
            self.assertEqual(mock_download.call_count, 3)
            for call in mock_download.call_args_list:
                self.assertEqual(call.kwargs["revision"], revision)
            self.assertEqual((cache / "models--example--vae/refs/main").read_text(), revision)
            self.assertEqual(set(runner.read_json(run / "checkpoints.json")), {"catvton", "base", "vae"})

    def test_recovery_does_not_regenerate_completed_output(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            previous = root / "runs" / "20261016T120000Z-1234abcd"
            previous.mkdir(parents=True)
            runner.write_json(previous / "status.json", {"state": "completed", "stage": "example"})
            runner.write_json(previous / "configuration.json", runner.read_json(SETUP / "manifest.json"))
            (previous / "result.png").write_bytes(b"synthetic saved result")
            runner.write_json(previous / "artifacts.json", {"result.png": runner.file_digest(previous / "result.png")})
            fake_fcntl = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=Mock())
            args = argparse_namespace(storage=str(root), execute=True, check=False, recover=previous.name)
            with patch.dict(sys.modules, {"fcntl": fake_fcntl}), patch.object(runner.subprocess, "Popen") as start, patch("sys.stdout"):
                runner.supervise(args)
            start.assert_not_called()
            self.assertEqual(len(list((root / "runs").iterdir())), 1)

    def test_worker_preserves_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            runner.write_json(run / "configuration.json", {})
            args = argparse_namespace(worker="preflight", run=str(run))
            with patch.object(runner.os, "chdir"), patch.object(runner, "preflight", side_effect=RuntimeError("native failed")):
                with self.assertRaisesRegex(RuntimeError, "native failed"):
                    runner.worker(args)
            self.assertIn("native failed", (run / "preflight-traceback.txt").read_text())

    def test_failed_measurement_keeps_original_error(self):
        from unittest.mock import MagicMock
        torch = MagicMock()
        torch.cuda.mem_get_info.return_value = (20 * runner.GIB, 24 * runner.GIB)
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, "memory", side_effect=[{}, RuntimeError("lost GPU")]):
            with self.assertRaisesRegex(ValueError, "real failure"):
                with runner.measure(Path(folder), "test", torch):
                    raise ValueError("real failure")
            metrics = runner.read_json(Path(folder) / "test-metrics.json")
            self.assertFalse(metrics["succeeded"])
            self.assertIn("lost GPU", metrics["measurement_error"])

    def test_model_manifest(self):
        manifest = runner.read_json(SETUP / "manifest.json")
        self.assertEqual(set(manifest["models"]), {"catvton", "base", "vae"})
        self.assertEqual(len(manifest["models"]["catvton"]["files"]), 6)
        self.assertIn("safety_checker/pytorch_model.bin", manifest["models"]["base"]["files"])
        for item in list(manifest["sources"].values()) + list(manifest["models"].values()):
            self.assertRegex(item["revision"], r"^[a-f0-9]{40}$")
        for model in manifest["models"].values():
            for file in model["files"].values():
                self.assertGreater(file["size"], 0)
                self.assertEqual(len(file["digest"]), 64 if file["algorithm"] == "sha256" else 40)

    def test_dependencies_are_exact_and_unique(self):
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name
        names = []
        for line in (SETUP / "requirements.lock").read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            req = Requirement(line)
            self.assertEqual(len(req.specifier), 1)
            self.assertEqual(next(iter(req.specifier)).operator, "==")
            names.append(canonicalize_name(req.name))
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("opencv-python-headless", names)
        self.assertNotIn("opencv-python", names)

    def test_only_official_algorithms_and_no_manual_mask(self):
        source = (SETUP / "run_example.py").read_text()
        self.assertIn("from model.cloth_masker import AutoMasker, vis_mask", source)
        self.assertIn("from model.pipeline import CatVTONPipeline", source)
        self.assertIn('maps = automasker(person, example["category"])', source)
        self.assertIn('mask = processor.blur(maps["mask"]', source)
        for forbidden in ("ImageDraw", "catvton_quality_experiments", "preset_person_mask", "scheduler.step", "skip_safety_check=True"):
            self.assertNotIn(forbidden, source)
        self.assertIn('env["HF_HUB_OFFLINE"]', source)

    def test_docker_source_pins_context_and_idle_default(self):
        manifest = runner.read_json(SETUP / "manifest.json")
        dockerfile = (SETUP / "Dockerfile").read_text()
        self.assertRegex(dockerfile, r"FROM .*@sha256:[a-f0-9]{64}")
        self.assertIn('CMD ["sleep", "infinity"]', dockerfile)
        self.assertNotIn("COPY .", dockerfile)
        self.assertNotIn("--execute", dockerfile)
        self.assertIn("TORCH_CUDA_ARCH_LIST=8.9", dockerfile)
        for item in manifest["sources"].values():
            self.assertIn(item["revision"], dockerfile)
        for filename in ("requirements.lock", "manifest.json", "verify_lock.py", "run_example.py"):
            self.assertTrue((SETUP / filename).is_file())
            self.assertIn("!" + filename, (SETUP / ".dockerignore").read_text())


def argparse_namespace(**kwargs):
    from argparse import Namespace
    return Namespace(**kwargs)


if __name__ == "__main__":
    unittest.main()
