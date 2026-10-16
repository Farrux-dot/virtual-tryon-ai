"""Offline tests for the self-contained notebook; mocks are NOT GPU inference."""
import ast
from contextlib import nullcontext, redirect_stdout
import hashlib
import gc
import numpy as np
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
              metadata=metadata, gc=gc,
              RUN=root, ZIP_PATH=root.parent/(root.name+".zip"), NEXT_STAGE=1, STOPPED=False)
    nodes = []
    constants = {"CODE_SHA","MODELS","CORE","KNOWN_UNUSED_WARNINGS","CONFIG",
                 "REFERENCE_PERSON_SHA256","MASK_FILES","MASK_ADDITIONS","MASK_PACKAGE_SHA256","MASK_ROOTS"}
    for tree in TREES:
        for node in tree.body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                nodes.append(node)
            elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in node.targets):
                nodes.append(node)
    exec(compile(ast.Module(body=nodes,type_ignores=[]), "notebook-definitions", "exec"), ns)
    ns["MODELS"]["catvton"]["files"].update(ns["MASK_FILES"])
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
            ("catvton_kaggle_checks.py",["dependency_report"])):
            original = ast.parse((ROOT/"notebooks"/helper).read_text(encoding="utf-8-sig"))
            for name in names:
                old = next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name==name)
                new = next(n for t in TREES for n in t.body if isinstance(n,ast.FunctionDef) and n.name==name)
                self.assertEqual(ast.dump(old),ast.dump(new),name)

    def test_no_manual_fallback_or_previous_session_dependency(self):
        code = "\n".join(CODE)
        executable = "\n".join(ast.unparse(tree) for tree in TREES)
        for bad in ("build_preset_mask","TRACE =","manual_mask_file","MASK_PATH",
                    "supplied_portrait_manual_trace","google.colab","catvton_kaggle_load import",
                    "catvton_quality_experiments import","/content/","catvton_diagnostics"):
            self.assertNotIn(bad,executable)
        self.assertIn('"-m","pip","check"',code)
        self.assertIn('cache = Path("/tmp/',code)
        calls = [n for t in TREES for n in ast.walk(t) if isinstance(n,ast.Call)]
        self.assertEqual(sum(isinstance(n.func,ast.Name) and n.func.id=="pipeline" for n in calls),1)
        self.assertIn("CUDA_VISIBLE_DEVICES=\"0\"",code)

    def test_eleven_checkpoints_and_pinned_source(self):
        self.assertEqual(self.ns["CODE_SHA"],"7818397f25613beedb3d861a34769f607cfcf3b1")
        models = self.ns["MODELS"]
        self.assertEqual(sum(len(v["files"]) for v in models.values()),11)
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

    def synthetic_maps(self):
        # Label-map fixtures only, not segmentations generated by a real model.
        size = (768,1024)
        maps = {k:Image.new("L",size,0) for k in ("mask","densepose","schp_lip","schp_atr")}
        for key,value in (("mask",255),("schp_lip",5),("schp_atr",4),("densepose",1)):
            ImageDraw.Draw(maps[key]).rectangle((260,350,510,700),fill=value)
        for name,lip,atr,box in (
            ("face",13,11,(320,160,440,250)),("hair",2,2,(320,80,440,120)),
            ("arms",14,14,(110,400,170,650)),("pants",9,6,(300,850,450,950))):
            ImageDraw.Draw(maps["schp_lip"]).rectangle(box,fill=lip)
            ImageDraw.Draw(maps["schp_atr"]).rectangle(box,fill=atr)
        ImageDraw.Draw(maps["densepose"]).rectangle((110,700,170,770),fill=3)
        # SCHP palette images must retain label indices (not luminance values).
        maps["schp_lip"] = maps["schp_lip"].convert("P")
        maps["schp_atr"] = maps["schp_atr"].convert("P")
        return maps

    def prepare_mock_inputs(self, bad=False):
        ns = self.ns
        ns["NEXT_STAGE"] = 4
        ns["person_source"] = Image.new("RGB",(768,1024),"white")
        ns["garment_source"] = Image.new("RGB",(400,600),"orange")
        ns["REPORT"]["inputs"] = {"person_sha256":"synthetic-fixture"}
        ns["paths"] = {"catvton":self.root}
        ns["REPO"] = self.root
        ns["source_revision"] = Mock()
        ns["verify_model_files"] = Mock()
        ns["memory_snapshot"] = lambda:{"MemAvailable_gib":8}
        ns["torch"] = NS(cuda=NS(mem_get_info=lambda i:(10*2**30,15*2**30),
            empty_cache=Mock(),reset_peak_memory_stats=Mock(),synchronize=Mock(),
            max_memory_allocated=lambda i:2*2**30,max_memory_reserved=lambda i:3*2**30),
            inference_mode=nullcontext)
        maps = self.synthetic_maps()
        if bad:
            maps["densepose"] = Image.new("L",(768,1024),0)
        fake_masker = Mock(return_value=maps)
        fake_masker.densepose_processor = NS(execute_on_outputs=Mock())
        model = ModuleType("model")
        cloth = ModuleType("model.cloth_masker")
        cloth.AutoMasker = Mock(return_value=fake_masker)
        utils = ModuleType("utils")
        utils.resize_and_crop = Mock(side_effect=lambda im,size:ImageOps.fit(im,size))
        utils.resize_and_padding = Mock(side_effect=lambda im,size:ImageOps.pad(im,size,color="white"))
        processor = ModuleType("diffusers.image_processor")
        processor.VaeImageProcessor = NS(blur=Mock(side_effect=lambda im,blur_factor:im.filter(ImageFilter.GaussianBlur(blur_factor))))
        ns["input"] = lambda prompt:"APPROVE "+ns["file_sha"](self.root/"mask.png")[:12]
        with patch.dict(sys.modules,{"model":model,"model.cloth_masker":cloth,"utils":utils,
                                    "diffusers.image_processor":processor}):
            run_stage(4,ns)
        fake_masker.assert_called_once_with(ns["person_image"],mask_type="upper")
        self.assertEqual(ns["REPORT"]["mask_review"]["status"],"approved")
        return ns

    def test_automatic_mask_preparation_and_provenance(self):
        ns = self.prepare_mock_inputs()
        self.assertEqual(ns["mask"].size,(768,1024))
        self.assertIn("official AutoMasker",ns["REPORT"]["preprocessing"]["mask_method"])
        for name in ("automatic-mask.png","automatic-densepose.png","automatic-schp_lip.png",
                     "automatic-schp_atr.png","mask.png","mask-effective.png","mask-screening.json"):
            self.assertTrue((self.root/name).is_file(),name)
        self.assertTrue(ns["REPORT"]["mask_screening"]["screening_passed"])

    def test_empty_detection_stops_without_fallback(self):
        with self.assertRaisesRegex(RuntimeError,"Invalid/empty.*densepose"):
            self.prepare_mock_inputs(bad=True)
        self.assertTrue(self.ns["STOPPED"])
        self.assertNotIn("pipeline",self.ns)
        self.assertEqual(self.ns["REPORT"]["automatic_mask"],"failed")
        self.assertTrue(self.ns["ZIP_PATH"].exists())

    def test_protected_arms_overlap_rejected(self):
        maps = self.synthetic_maps()
        ImageDraw.Draw(maps["mask"]).rectangle((110,400,170,650),fill=255)
        screening = self.ns["assess_auto_mask"](maps,maps["mask"],"fixture")
        self.assertFalse(screening["screening_passed"])
        self.assertTrue(any("exposed_arms" in f for f in screening["failures"]))

    def test_missing_collar_sample_rejected_for_supplied_photo(self):
        maps = self.synthetic_maps()
        screening = self.ns["assess_auto_mask"](maps,maps["mask"],self.ns["REFERENCE_PERSON_SHA256"])
        self.assertTrue(any("collar" in f for f in screening["failures"]))

    def test_insufficient_shirt_coverage_rejected(self):
        maps = self.synthetic_maps()
        wrong = Image.new("L",(768,1024),0)
        result = self.ns["assess_auto_mask"](maps,wrong,"fixture")
        self.assertFalse(result["screening_passed"])

    def test_approval_required_and_invalidated_by_mask_change(self):
        ns = self.prepare_mock_inputs()
        ns["input"] = lambda prompt:"NO"
        with self.assertRaisesRegex(RuntimeError,"not visually approved"):
            ns["require_mask_review"](ns["file_sha"](self.root/"mask.png"),ns["REPORT"]["mask_screening"])
        Image.new("L",(768,1024),0).save(self.root/"mask.png")
        with self.assertRaisesRegex(RuntimeError,"Missing/stale approval"):
            ns["verify_reviewed_mask"]()

    def test_unapproved_mask_blocks_loading_and_inference(self):
        self.ns["NEXT_STAGE"] = 5
        with self.assertRaisesRegex(RuntimeError,"Missing/stale approval"):
            run_stage(5,self.ns)
        self.assertNotIn("pipeline",self.ns)

    def test_dependency_plan_never_replaces_installed_packages(self):
        name = "fvcore"
        entry = dict(metadata=dict(name=name,version=self.ns["MASK_ADDITIONS"][name]),
                     download_info=dict(url="https://files.pythonhosted.org/test.tar.gz",
                       archive_info={"hashes":{"sha256":self.ns["MASK_PACKAGE_SHA256"][name]}}))
        good = self.ns["validate_install_plan"]({"install":[entry]},{},{name:"missing"})
        self.assertIn("#sha256=",good[0])
        with self.assertRaisesRegex(RuntimeError,"existing/unreviewed"):
            self.ns["validate_install_plan"]({"install":[entry]},{name:"installed"},{name:"missing"})
        entry["download_info"]["archive_info"]["hashes"]["sha256"] = "wrong"
        with self.assertRaisesRegex(RuntimeError,"archive hash"):
            self.ns["validate_install_plan"]({"install":[entry]},{},{name:"missing"})

    def test_import_probes_compile(self):
        for tree in TREES:
            for node in tree.body:
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id.endswith("IMPORT_PROBE") for t in node.targets):
                    compile(ast.literal_eval(node.value),"subprocess-probe","exec")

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
        ns["NEXT_STAGE"] = 6  # Model construction is mocked, not executed locally.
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
            self.assertTrue({"result.png","comparison.png","configuration.json","metrics.json","report.json","mask.png","garment.png","automatic-densepose.png","mask-review.json"}.issubset(z.namelist()))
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
        self.assertEqual(self.ns["file_sha"](portrait),self.ns["REFERENCE_PERSON_SHA256"])
        self.assertEqual(self.ns["safe_image"](portrait).size,(2994,4491))


if __name__ == "__main__":
    unittest.main()
