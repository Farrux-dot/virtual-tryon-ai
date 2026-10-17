"""Offline safety tests; these do not build an image or contact GitHub."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docker/catvton"
WORKFLOW = ROOT / ".github/workflows/catvton-docker.yml"
spec = importlib.util.spec_from_file_location("catvton_ci", SOURCE / "ci.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


class CatvtonCITests(unittest.TestCase):
    def good_resources(self):
        return dict(architecture="x86_64", cpus=4, available_ram_gib=14,
                    free_disk_gib={"/var/lib/docker": 80, "/tmp": 80})

    def test_resource_admission(self):
        self.assertEqual(ci.blockers(self.good_resources()), [])

    def test_documented_standard_allocations_fail_closed(self):
        for memory, cpus in [(16, 4), (8, 2)]:
            data = self.good_resources()
            data.update(cpus=cpus, available_ram_gib=memory, free_disk_gib={"/var/lib/docker": 14})
            issues = ci.blockers(data)
            self.assertTrue(any("Free disk" in s for s in issues))
            if memory == 8:
                self.assertTrue(any("RAM" in s for s in issues))

    def test_each_resource_and_filesystem_is_checked(self):
        for key, value, text in [("architecture", "arm64", "Architecture"),
                                 ("cpus", 1, "CPU"), ("available_ram_gib", 11.9, "RAM"),
                                 ("free_disk_gib", {"/docker": 80, "/containerd": 2}, "containerd")]:
            data = self.good_resources(); data[key] = value
            self.assertTrue(any(text in s for s in ci.blockers(data)))

    def test_blocked_preflight_never_stages_or_builds(self):
        data = self.good_resources(); data["available_ram_gib"] = 7
        env = dict(GITHUB_RUN_ID="1", GITHUB_REPOSITORY="owner/repo", GITHUB_SHA="a" * 40)
        with tempfile.TemporaryDirectory() as temp, patch.dict(ci.os.environ, env), \
             patch.object(ci, "resources", return_value=data), patch.object(ci, "capture", return_value="Docker"), \
             patch.object(ci, "stage_context") as stage, patch("sys.stdout"):
            with self.assertRaisesRegex(RuntimeError, "No image pulled/built"):
                ci.preflight(Path(temp))
            stage.assert_not_called()
            self.assertTrue(json.loads((Path(temp) / "preflight.json").read_text())["blockers"])

    def test_allowlist_excludes_private_material_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root / "source"; source.mkdir()
            for name in (*ci.FILES, ".dockerignore"):
                (source / name).write_bytes((SOURCE / name).read_bytes())
            for name in ("person.jpg", "model.safetensors", ".env", "result.png", "dataset.csv"):
                (source / name).write_text("must not transfer")
            target = root / "staged"
            hashes = ci.stage_context(source, target)
            self.assertEqual(set(hashes), set((*ci.FILES, ".dockerignore")))
            self.assertEqual({p.name for p in target.iterdir()}, set(hashes))
            for name in hashes:
                self.assertEqual((source / name).read_bytes(), (target / name).read_bytes())
            with self.assertRaisesRegex(RuntimeError, "reuse context"):
                ci.stage_context(source, target)

    def test_changed_allowlist_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root / "source"; source.mkdir()
            for name in ci.FILES:
                (source / name).write_bytes((SOURCE / name).read_bytes())
            (source / ".dockerignore").write_text("**\n!*.jpg\n")
            with self.assertRaisesRegex(RuntimeError, "allowlist changed"):
                ci.stage_context(source, root / "staged")

    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(Path, "is_symlink", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "Invalid/non-regular"):
                ci.stage_context(SOURCE, Path(temp) / "staged")

    def test_private_only_and_unverifiable_post_push_failure(self):
        self.assertIn("private", ci.require_private({"visibility": "private"}))
        self.assertIn("default to private", ci.require_private(None))
        for value in ("public", "internal", None):
            with self.assertRaises(RuntimeError):
                ci.require_private({"visibility": value})
        with self.assertRaises(RuntimeError):
            ci.require_private(None, must_exist=True)

    def test_api_errors_do_not_retry_or_assume_private(self):
        with patch.dict(ci.os.environ, {"GH_TOKEN": "synthetic-not-a-secret"}):
            for code in (403, 429, 500):
                error = HTTPError("https://api.github.com/example", code, "failed", {}, None)
                with patch.object(ci, "urlopen", side_effect=error) as request:
                    with self.assertRaisesRegex(RuntimeError, str(code)):
                        ci.package_metadata("/example")
                    self.assertEqual(request.call_count, 1)

    def test_image_names_and_digest_fail_closed(self):
        package, base, tag = ci.image_names("Owner/Repo", "a" * 40, "100", "2")
        self.assertEqual(package, "repo-catvton")
        self.assertEqual(base, "ghcr.io/owner/repo-catvton")
        self.assertTrue(tag.endswith("-run-100-2"))
        value = base + "@sha256:" + "b" * 64
        self.assertEqual(ci.select_digest([value], base), value)
        for digests in ([], [value, value], ["other@sha256:" + "b" * 64]):
            with self.assertRaises(RuntimeError):
                ci.select_digest(digests, base)

    def test_workflow_order_and_guardrails(self):
        text = WORKFLOW.read_text()
        ast.parse((SOURCE / "ci.py").read_text())
        self.assertIn("workflow_dispatch:", text)
        self.assertNotIn("pull_request:", text)
        self.assertNotIn("\n  push:", text)
        self.assertIn("runs-on: ubuntu-22.04", text)
        self.assertIn("timeout-minutes: 360", text)
        self.assertIn("cancel-in-progress: false", text)
        self.assertIn("persist-credentials: false", text)
        self.assertIn("--network none", text)
        self.assertLess(text.index("ci.py preflight"), text.index("docker build --platform"))
        self.assertLess(text.index("/verify_lock.py"), text.index("docker push"))
        self.assertLess(text.index("ci.py privacy --must-exist"), text.index("ci.py digest"))
        for forbidden in ("continue-on-error", "docker system prune", "--execute", "--gpus", "id-token: write"):
            self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main()
