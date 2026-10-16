"""Offline tests for the self-contained notebook; mocks are NOT GPU inference."""
import ast
from contextlib import nullcontext, redirect_stdout
import hashlib
import importlib.metadata as metadata
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import traceback
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import zipfile

from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
NB = json.loads((ROOT/"notebooks/catvton_kaggle_complete.ipynb").read_text(encoding="utf-8"))
CODE = ["".join(c["source"]) for c in NB["cells"] if c["cell_type"] == "code"]
TREES = [ast.parse(c) for c in CODE]


def namespace(root):
    from contextlib import contextmanager, redirect_stderr
    from datetime import datetime, timezone
    ns = dict(Path=Path, hashlib=hashlib, json=json, sys=sys, os=os, time=time,
              traceback=traceback, zipfile=zipfile, subprocess=subprocess,
              contextmanager=contextmanager, redirect_stdout=redirect_stdout,
              redirect_stderr=redirect_stderr, datetime=datetime, timezone=timezone,
              Image=Image, ImageDraw=ImageDraw, ImageOps=ImageOps, random=random,
              metadata=metadata, MASK_MODE="supplied_portrait_manual_trace",
              RUN=root, ZIP_PATH=root.parent/(root.name+".zip"), NEXT_STAGE=1, STOPPED=False)
    nodes = []
    constants = {"CODE_SHA","MODELS","CORE","KNOWN_UNUSED_WARNINGS","CONFIG",
                 "SOURCE_FILE_SHA256","SOURCE_SIZE","SOURCE_RGB_SHA256","TRACE"}
    for tree in TREES:
        for node in tree.body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                nodes.append(node)
            elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in node.targets):
                nodes.append(node)
    exec(compile(ast.Module(body=nodes,type_ignores=[]), "notebook-definitions", "exec"), ns)
    ns["REPORT"] = dict(run_id=root.name, status="queued", model_loading="not_run",
                        inference="not_run", stages=[],errors=[])
    return ns


def run_stage(index, ns):
    blocks = [n for n in TREES[index-1].body if isinstance(n,ast.With)]
    if len(blocks) != 1:
        raise AssertionError("Expected exactly one guarded stage")
    exec(compile(ast.Module(body=blocks,type_ignores=[]), f"stage-{index}", "exec"), ns)


def stub_modules():
    ip = ModuleType("IPython")
    display = ModuleType("IPython.display")
    display.display = Mock()
    display.FileLink = lambda p:p
    ip.display = display
    return {"IPython":ip,"IPython.display":display}


class CompleteNotebookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/"run"
        self.root.mkdir()
        self.ns = namespace(self.root)
        self.modules = patch.dict(sys.modules, stub_modules())
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.silence = redirect_stdout(io.StringIO())
        self.silence.__enter__()
        self.addCleanup(self.silence.__exit__,None,None,None)

    def test_structure_and_seven_python_cells(self):
        self.assertEqual((NB["nbformat"], NB["nbformat_minor"]), (4,5))
        self.assertEqual(len(CODE),7)
        self.assertEqual(len({c["id"] for c in NB["cells"]}),len(NB["cells"]))
        for cell in NB["cells"]:
            self.assertIsInstance(cell["metadata"],dict)
            self.assertIsInstance(cell["source"],list)
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"],[])
                compile("".join(cell["source"]),cell["id"],"exec")
        for i, tree in enumerate(TREES,1):
            block = next(n for n in tree.body if isinstance(n,ast.With))
            self.assertEqual(block.items[0].context_expr.args[0].value,i)

    def test_embedded_reused_code_matches_reviewed_helpers(self):
        for helper, names in (
            ("catvton_kaggle_load.py",["construct_pipeline","verify_file","source_revision"]),
            ("catvton_kaggle_checks.py",["dependency_report"]),
            ("preset_person_mask_cell.py",["crop_box","build_preset_mask"])):
            original = ast.parse((ROOT/"notebooks"/helper).read_text(encoding="utf-8-sig"))
            for name in names:
                old = next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name==name)
                new = next(n for t in TREES for n in t.body if isinstance(n,ast.FunctionDef) and n.name==name)
                self.assertEqual(ast.dump(old),ast.dump(new),name)

    def test_no_installer_helpers_or_previous_session_dependency(self):
        code = "\n".join(CODE)
        executable = "\n".join(ast.unparse(tree) for tree in TREES)
        for bad in ("pip install","google.colab","catvton_kaggle_load import",
                    "catvton_quality_experiments import","/content/","catvton_diagnostics"):
            self.assertNotIn(bad,executable)
        self.assertIn('"-m","pip","check"',code)
        self.assertIn('cache = Path("/tmp/',code)
        calls = [n for t in TREES for n in ast.walk(t) if isinstance(n,ast.Call)]
        self.assertEqual(sum(isinstance(n.func,ast.Name) and n.func.id=="pipeline" for n in calls),1)
        self.assertIn("CUDA_VISIBLE_DEVICES=\"0\"",code)

    def test_six_checkpoints_and_pinned_source(self):
        self.assertEqual(self.ns["CODE_SHA"],"7818397f25613beedb3d861a34769f607cfcf3b1")
        models = self.ns["MODELS"]
        self.assertEqual(sum(len(v["files"]) for v in models.values()),6)
        self.assertEqual(models["vae"]["revision"],"31f26fdeee1355a5c34592e401dd41e45d25a493")
        self.assertTrue(all(len(v["revision"])==40 for v in models.values()))

    def test_streaming_hash_checks_and_revision_rejection(self):
        f = self.root/"small"; f.write_bytes(b"abc")
        result = self.ns["verify_file"](f,[3,"sha256",hashlib.sha256(b"abc").hexdigest()])
        self.assertEqual(result["size"],3)
        with self.assertRaisesRegex(RuntimeError,"checksum mismatch"):
            self.ns["verify_file"](f,[3,"sha256","wrong"])
        with self.assertRaisesRegex(RuntimeError,"Snapshot revision"):
            self.ns["verify_model_files"]({k:self.root for k in self.ns["MODELS"]})

    def test_error_exports_traceback_and_blocks_next_stage(self):
        with self.assertRaisesRegex(ValueError,"specific failure"):
            with self.ns["stage"](1,"test"):
                print("before failure")
                raise ValueError("specific failure")
        self.assertEqual(self.ns["REPORT"]["status"],"failed")
        with zipfile.ZipFile(self.ns["ZIP_PATH"]) as z:
            self.assertIn("specific failure",z.read("test-traceback.txt").decode())
            self.assertIn("before failure",z.read("test.log").decode())
        with self.assertRaisesRegex(RuntimeError,"Stopped or out of order"):
            with self.ns["stage"](2,"next"):
                self.fail("must stop")

    def test_completed_stage_cannot_be_repeated_or_skipped(self):
        with self.ns["stage"](1,"test"):
            pass
        for number in (1,3):
            with self.assertRaisesRegex(RuntimeError,"out of order"):
                with self.ns["stage"](number,"bad"):
                    self.fail("out of order")
        self.assertTrue(self.ns["ZIP_PATH"].exists())

    def test_zip_excludes_weights_source_and_other_runs(self):
        (self.root/"weights.bin").write_bytes(b"not an artifact")
        nested = self.root/"CatVTON"; nested.mkdir()
        (nested/"private.png").write_bytes(b"not a top-level artifact")
        (self.root/"result.png").write_bytes(b"test output")
        self.ns["export_report"]()
        with zipfile.ZipFile(self.ns["ZIP_PATH"]) as z:
            self.assertIn("result.png",z.namelist())
            self.assertNotIn("weights.bin",z.namelist())
            self.assertNotIn("CatVTON/private.png",z.namelist())

    def test_dependency_graph_distinguishes_required_and_unused(self):
        dist = lambda v,req: NS(version=v,requires=req)
        report = self.ns["dependency_report"]({
            "root":dist("1",["required>=2"]),
            "required":dist("1",[]),
            "unused":dist("1",["missing>=1"])},["root"])
        self.assertTrue(any("required" in b for b in report["blockers"]))
        self.assertTrue(any("unused" in b for b in report["outside_declared_graph"]))
        self.assertEqual(len(self.ns["KNOWN_UNUSED_WARNINGS"]),6)

    def test_input_validation_without_downloads(self):
        with self.assertRaises(FileNotFoundError):
            self.ns["locate_image"](str(self.root/"missing"),"person")
        f = self.root/"person.jpg"
        Image.new("RGB",(120,180),"orange").save(f)
        image = self.ns["safe_image"](f)
        self.assertEqual(image.size,(120,180))
        with self.assertRaisesRegex(AssertionError,"only for"):
            self.ns["build_preset_mask"]((120,180))

    def prepare_mock_inputs(self, manual=False):
        # Real PIL image operations; official geometry/blur imports are test doubles.
        ns = self.ns
        ns["NEXT_STAGE"] = 5
        ns["person_path"] = self.root/"input.jpg"
        ns["person_path"].write_bytes(b"fixture")
        ns["SOURCE_FILE_SHA256"] = hashlib.sha256(b"fixture").hexdigest()
        ns["person_source"] = Image.new("RGB",(2994,4491),"white")
        ns["garment_source"] = Image.new("RGB",(400,600),"orange")
        if manual:
            ns["MASK_MODE"] = "manual_mask_file"
            mask = Image.new("L",(768,1024),0)
            ImageDraw.Draw(mask).rectangle((200,300,500,800),fill=255)
            ns["manual_source"] = mask
        utils = ModuleType("utils")
        utils.resize_and_crop = Mock(side_effect=lambda im,size: im.crop(ns["crop_box"](im.size,size)).resize(size,Image.Resampling.LANCZOS))
        utils.resize_and_padding = Mock(side_effect=lambda im,size: ImageOps.pad(im,size,color="white"))
        processor = ModuleType("diffusers.image_processor")
        processor.VaeImageProcessor = NS(blur=Mock(side_effect=lambda im,blur_factor:im.filter(ImageFilter.GaussianBlur(blur_factor))))
        with patch.dict(sys.modules,{"utils":utils,"diffusers.image_processor":processor}):
            run_stage(5,ns)
        self.assertEqual(utils.resize_and_crop.call_count,1)
        processor.VaeImageProcessor.blur.assert_called_once()
        return ns

    def test_manual_trace_preparation_and_explicit_provenance(self):
        ns = self.prepare_mock_inputs()
        self.assertEqual(ns["mask"].size,(768,1024))
        self.assertEqual(ns["mask"].mode,"L")
        self.assertIn("not DensePose",ns["REPORT"]["preprocessing"]["mask_method"])
        self.assertTrue((self.root/"mask-raw.png").is_file())
        self.assertGreater(ns["REPORT"]["preprocessing"]["mask_coverage"],0.02)

    def test_user_mask_supported_without_trace(self):
        self.ns["build_preset_mask"] = Mock(side_effect=AssertionError("must not use trace"))
        ns = self.prepare_mock_inputs(manual=True)
        self.assertIn("user-supplied",ns["REPORT"]["preprocessing"]["mask_method"])

    def mock_inference(self, fail=False):
        ns = self.prepare_mock_inputs()
        cuda = NS(manual_seed_all=Mock(),empty_cache=Mock(),synchronize=Mock(),
                  reset_peak_memory_stats=Mock(),max_memory_allocated=lambda i:4*2**30,
                  max_memory_reserved=lambda i:5*2**30)
        generator = NS(manual_seed=Mock(return_value="seeded-generator"))
        ns["torch"] = NS(cuda=cuda,manual_seed=Mock(),Generator=Mock(return_value=generator),
                         inference_mode=nullcontext)
        image = Image.new("RGB",(768,1024),"orange")
        ImageDraw.Draw(image).rectangle((100,100,200,200),fill="white")
        ns["pipeline"] = Mock(side_effect=RuntimeError("synthetic CUDA failure") if fail else None,
                             return_value=[image])
        ns["source_revision"] = Mock()
        ns["audit"] = {"resolved":{}}
        ns["REPO"] = self.root
        ns["REPORT"]["model_loading"] = "completed"
        ns["REPORT"]["load_seconds"] = 1.25  # Synthetic; never presented as measured GPU result.
        numpy = ModuleType("numpy"); numpy.random = NS(seed=Mock())
        with patch.dict(sys.modules,{"numpy":numpy}):
            run_stage(6,ns)
        return ns

    def test_mock_inference_export_pipeline_order_and_metrics(self):
        ns = self.mock_inference()
        ns["pipeline"].assert_called_once()
        kw = ns["pipeline"].call_args.kwargs
        self.assertEqual((kw["num_inference_steps"],kw["guidance_scale"],kw["eta"]),(50,2.5,1.0))
        self.assertEqual((kw["width"],kw["height"]),(768,1024))
        self.assertEqual(kw["generator"],"seeded-generator")
        self.assertEqual(ns["REPORT"]["inference"],"completed")
        self.assertEqual(ns["REPORT"]["inference_peak_allocated_gib"],4)
        self.assertTrue((self.root/"result.png").is_file())
        # Execute real final-stage code: validates its variable dependencies and ZIP contents.
        run_stage(7,ns)
        self.assertEqual(ns["REPORT"]["status"],"completed")
        with zipfile.ZipFile(ns["ZIP_PATH"]) as z:
            self.assertTrue({"result.png","comparison.png","configuration.json","metrics.json","report.json","mask.png","garment.png"}.issubset(z.namelist()))
            self.assertEqual(json.loads(z.read("report.json"))["inference"],"completed")

    def test_mock_gpu_error_not_success_and_no_retry(self):
        with self.assertRaisesRegex(RuntimeError,"synthetic CUDA failure"):
            self.mock_inference(fail=True)
        self.assertEqual(self.ns["REPORT"]["inference"],"failed")
        self.assertFalse((self.root/"result.png").exists())
        self.ns["pipeline"].assert_called_once()
        with zipfile.ZipFile(self.ns["ZIP_PATH"]) as z:
            self.assertIn("synthetic CUDA failure",z.read("inference-traceback.txt").decode())
            self.assertNotIn("result.png",z.namelist())
        with self.assertRaisesRegex(RuntimeError,"out of order"):
            run_stage(7,self.ns)

    def test_supplied_portrait_hash_if_available(self):
        portrait = Path("C:/Users/FarruxHP_2000/Desktop/person.png.jpg")
        if not portrait.exists():
            self.skipTest("Private local portrait deliberately not stored in Git")
        self.assertEqual(self.ns["file_sha"](portrait),self.ns["SOURCE_FILE_SHA256"])
        self.assertEqual(self.ns["safe_image"](portrait).size,self.ns["SOURCE_SIZE"])


if __name__ == "__main__":
    unittest.main()
