"""Offline notebook checks: no pip installs, network, weights or GPU execution.

Run: python -m unittest discover -s tests -v
Requires packaging (already available in the local validation interpreter).
These checks are not full nbformat schema validation or a Colab execution test.
"""
import ast
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/catvton_t4_evaluation.ipynb"
NB = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
CODE = ["".join(c["source"]) for c in NB["cells"] if c["cell_type"] == "code"]


def containing(text):
    return next(code for code in CODE if text in code)


def extract_functions(source, names):
    definitions = [n for n in ast.walk(ast.parse(source))
                   if isinstance(n, ast.FunctionDef) and n.name in names]
    return compile(ast.Module(body=definitions, type_ignores=[]), "notebook-functions", "exec")


class NotebookTests(unittest.TestCase):
    def test_structure_and_all_python(self):
        self.assertEqual(NB["nbformat"], 4)
        ids = [c["id"] for c in NB["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(CODE), 10)
        for cell in NB["cells"]:
            self.assertIsInstance(cell["metadata"], dict)
            self.assertTrue(all(isinstance(line, str) for line in cell["source"]))
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                compile("".join(cell["source"]), cell["id"], "exec")

    def test_child_probe_compiles_without_model_call(self):
        tree = ast.parse(containing("probe_code ="))
        probe = next(n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "probe_code" for t in n.targets))
        compile(probe, "native-probe", "exec")
        self.assertNotIn("from_pretrained", probe)
        self.assertNotIn("pipeline(", probe)
        self.assertIn("torchvision.ops.nms", probe)
        self.assertIn("torch.from_numpy", probe)

    def test_no_kernel_kill_or_blanket_upgrade(self):
        for source in CODE:
            self.assertNotIn("SIGKILL", source)
            self.assertNotIn("os.kill", source)
            self.assertNotIn('"--upgrade"', source)
            self.assertNotIn('"--no-deps"', source)
        installer = containing('with stage("02-install")')
        self.assertIn('"--only-binary=:all:"', installer)
        self.assertIn('"--report"', installer)
        self.assertIn('"pip", "check"', installer)

    def test_inference_defaults_to_disabled(self):
        tree = ast.parse(containing("RUN_SINGLE_INFERENCE ="))
        assignments = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "RUN_SINGLE_INFERENCE" for t in n.targets)]
        self.assertIs(assignments[0].value.value, False)
        # Execute just the flag and its following assertion: cannot reach model code.
        body = tree.body[0].body  # stage context
        with self.assertRaisesRegex(AssertionError, "Inference is disabled"):
            exec(compile(ast.Module(body=body[:2], type_ignores=[]), "gate", "exec"), {})

    def test_dependency_closure_markers_extras_and_cycles(self):
        def dist(*requirements):
            return SimpleNamespace(requires=list(requirements))
        namespace = {
            "Requirement": Requirement, "canonicalize_name": canonicalize_name,
            "default_environment": default_environment,
            "all_dists": {
                "core": dist('bridge[fast]>=1', 'windows-only; sys_platform == "not-a-platform"'),
                "bridge": dist('core', 'native; extra == "fast"', 'optional; extra == "unused"'),
                "native": dist(), "unrelated": dist('numpy>=2'),
            },
        }
        exec(extract_functions(containing("def dependency_closure"),
                               {"active_requirement", "dependency_closure"}), namespace)
        names, visited = namespace["dependency_closure"](["core"])
        self.assertEqual(names, {"core", "bridge", "native"})
        self.assertIn(("bridge", ("fast",)), visited)
        self.assertFalse(namespace["active_requirement"](Requirement('optional; extra == "unused"')))

    def installer_namespace(self, directory, saved=None):
        root = Path(directory)
        repo = root / "CatVTON"
        repo.mkdir()
        marker = root / "setup.json"
        if saved:
            marker.write_text(json.dumps(saved))
        calls, events = [], []
        ns = {"SETUP_ID": "v2", "CODE_SHA": "fixed-sha", "KERNEL_ID": "kernel-A",
              "PINS": {"numpy": "1.26.4"}, "MARKER": marker, "REPO": repo, "DIAG": root,
              "sys": sys, "json": json, "subprocess": subprocess,
              "stage": lambda name: nullcontext(),
              "logged_command": lambda args, filename, check=True: calls.append((args, filename)) or 0,
              "event": lambda *args, **kwargs: events.append((args, kwargs)),
              "shutil": SimpleNamespace(disk_usage=lambda path: SimpleNamespace(free=30 * 2**30))}
        return ns, calls, events

    def test_install_records_marker_without_restarting(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, calls, events = self.installer_namespace(directory)
            with patch.object(importlib.metadata, "version", return_value="1.26.4"), \
                    patch.object(subprocess, "check_output", return_value=""), \
                    patch("builtins.print"):
                exec(containing('with stage("02-install")'), ns)
            saved = json.loads(ns["MARKER"].read_text())
            self.assertEqual(saved["installed_kernel"], "kernel-A")
            self.assertEqual(saved["setup_id"], "v2")
            self.assertTrue(any("install-inference.txt" == name for _, name in calls))
            self.assertTrue(any(args[1] == "checkpointed" for args, _ in events))

    def test_matching_marker_skips_pip(self):
        for kernel in ("kernel-A", "kernel-B"):
            with self.subTest(kernel=kernel), tempfile.TemporaryDirectory() as directory:
                ns, calls, _ = self.installer_namespace(directory, {"setup_id": "v2", "installed_kernel": kernel})
                with patch.object(importlib.metadata, "version", return_value="1.26.4"), \
                        patch.object(subprocess, "check_output", return_value="fixed-sha"), \
                        patch("builtins.print") as output:
                    exec(containing('with stage("02-install")'), ns)
                self.assertEqual(calls, [])
                expected = "RESTART REQUIRED" if kernel == "kernel-A" else "verified after restart"
                self.assertTrue(any(expected in str(call) for call in output.call_args_list))

    def test_same_kernel_audit_blocked_and_invalidates_prior_success(self):
        with tempfile.TemporaryDirectory() as directory:
            ns, _, _ = self.installer_namespace(directory, {"setup_id": "v2", "installed_kernel": "kernel-A"})
            ns["IMPORTS_VERIFIED"] = True
            with self.assertRaisesRegex(AssertionError, "Restart session manually"):
                exec(containing("ACKNOWLEDGE_NON_CORE_CONFLICTS ="), ns)
            self.assertIs(ns["IMPORTS_VERIFIED"], False)

    def test_double_load_blocked_before_cuda_calls(self):
        tree = ast.parse(containing('with stage("05-load")'))
        guards = tree.body[0].body[:3]
        ns = {"IMPORTS_VERIFIED": True, "base_path": "unused", "pipeline": object()}
        with self.assertRaisesRegex(AssertionError, "Model already loaded"):
            exec(compile(ast.Module(body=guards, type_ignores=[]), "load-gates", "exec"), ns)

    def test_core_vs_outside_conflicts_stop_before_native_probe(self):
        for owner in ("numpy", "unrelated"):
            with self.subTest(owner=owner), tempfile.TemporaryDirectory() as directory:
                ns, _, _ = self.installer_namespace(directory, {"setup_id": "v2", "installed_kernel": "kernel-B"})
                distributions = [SimpleNamespace(metadata={"Name": name}, version="1.26.4",
                                                requires=["bridge>=2"] if name == owner else [])
                                 for name in ("numpy", "unrelated", "bridge", "google-colab", "ipykernel", "ipython")]
                with patch.object(importlib.metadata, "version", return_value="1.26.4"), \
                        patch.object(importlib.metadata, "distributions", return_value=distributions), \
                        patch.object(importlib.metadata, "distribution", side_effect=lambda name: next(d for d in distributions if d.metadata["Name"] == name)), \
                        patch.object(subprocess, "check_output", return_value="fixed-sha"), \
                        patch.object(subprocess, "run") as native_probe, \
                        patch("builtins.print"):
                    message = "Dependency blockers" if owner == "numpy" else "Review outside conflicts"
                    with self.assertRaisesRegex(AssertionError, message):
                        exec(containing("ACKNOWLEDGE_NON_CORE_CONFLICTS ="), ns)
                    native_probe.assert_not_called()
                audit = json.loads((ns["DIAG"] / "dependency-audit.json").read_text())
                key = "blocking_conflicts" if owner == "numpy" else "outside_declared_graph"
                self.assertEqual(len(audit[key]), 1)
                self.assertIn(owner, audit[key][0])

    def test_duplicate_metadata_uses_python_selection_not_last_or_highest(self):
        # Real metadata discovery; neither synthetic distribution is installed/imported.
        for versions in (("49.0.0", "3.4.8"), ("3.4.8", "49.0.0")):
            with self.subTest(versions=versions), tempfile.TemporaryDirectory() as directory:
                search_paths = []
                for index, version in enumerate(versions):
                    site = Path(directory) / str(index)
                    info = site / f"cryptography-{version}.dist-info"
                    info.mkdir(parents=True)
                    (info / "METADATA").write_text(
                        f"Metadata-Version: 2.1\nName: cryptography\nVersion: {version}\n", encoding="utf-8")
                    search_paths.append(str(site))
                ns = {"metadata": importlib.metadata, "canonicalize_name": canonicalize_name}
                exec(extract_functions(containing("def selected_distributions"), {"selected_distributions"}), ns)
                with patch.object(sys, "path", search_paths):
                    selected = ns["selected_distributions"]()
                    self.assertEqual(selected["cryptography"].version, versions[0])
                    self.assertEqual(selected["cryptography"].version, importlib.metadata.version("cryptography"))

    def test_failed_stage_records_traceback_and_boundary_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            samples = []
            ns = {"contextmanager": contextmanager, "datetime": datetime, "timezone": timezone,
                  "os": os, "json": json, "time": time, "threading": threading,
                  "traceback": traceback, "DIAG": Path(directory), "KERNEL_ID": "mock-kernel",
                  "diagnostic_id": "mock-session",
                  "memory_snapshot": lambda label: samples.append(label) or {"stage": label}}
            exec(extract_functions(containing("def memory_snapshot"), {"stage", "event"}), ns)
            with patch("builtins.print"), self.assertRaisesRegex(RuntimeError, "mock error"):
                with ns["stage"]("test-stage"):
                    raise RuntimeError("mock error")
            events = [json.loads(line) for line in (ns["DIAG"] / "events.jsonl").read_text().splitlines()]
            self.assertEqual([event["status"] for event in events], ["started", "failed"])
            self.assertEqual(samples, ["test-stage:before", "test-stage:after"])
            self.assertIn("mock error", (ns["DIAG"] / "test-stage-error.txt").read_text())


if __name__ == "__main__":
    unittest.main()
