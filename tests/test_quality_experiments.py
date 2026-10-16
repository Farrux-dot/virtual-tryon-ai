"""Offline tests only: no torch, network, model weights or GPU required."""
from pathlib import Path
import ast
import runpy
import unittest
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
Q = runpy.run_path(str(ROOT / "notebooks/catvton_quality_experiments.py"))
P = runpy.run_path(str(ROOT / "notebooks/preset_person_mask_cell.py"))


class QualityPreparationTests(unittest.TestCase):
    def test_approval_gates_before_io_or_optional_imports(self):
        with self.assertRaises(PermissionError):
            Q["run_case"]("not-present", "A", {})
        with self.assertRaises(PermissionError):
            Q["run_case"]("not-present", "A", {}, approved=True)
        with self.assertRaises(PermissionError):
            Q["prepare_official_mask"]("not-present", "not-present")

    def test_geometry_matches_baseline(self):
        self.assertEqual(Q["crop_box"]((2994,4491)), (0,249,2994,4241))
        for size in ((2994,4491),(2000,1000),(768,1024)):
            self.assertEqual(Q["crop_box"](size), P["crop_box"](size,(768,1024)))
        padded = Q["garment_pad"](Image.new("RGB", (400,600), "red"))
        self.assertEqual(padded.size,(768,1024))
        self.assertEqual(padded.getpixel((42,500)), (255,255,255))
        self.assertEqual(padded.getpixel((43,500)), (255,0,0))
        self.assertEqual(padded.getpixel((724,500)), (255,0,0))
        self.assertEqual(padded.getpixel((725,500)), (255,255,255))

    def test_candidate_mask_excludes_protected_regions(self):
        original = P["build_preset_mask"]()
        candidate, protected = Q["proposed_mask"](original)
        self.assertEqual(candidate.size,(768,1024))
        self.assertEqual(sorted(v for count,v in candidate.getcolors()), [0,255])
        self.assertIsNone(ImageChops.multiply(candidate,protected).getbbox())
        self.assertGreater(candidate.histogram()[255],original.histogram()[255])
        for xy in [(640,350),(640,550),(280,1350),(990,1300),(290,1650),(860,1650),(640,1750)]:
            self.assertEqual(candidate.getpixel(Q["projected_polygon"]([xy])[0]),0)
        self.assertEqual(candidate.getpixel((384,600)),255)
        self.assertEqual(original.getpixel((384,307)),0)
        self.assertEqual(candidate.getpixel((384,307)),255)

    def test_cleanup_retains_pixels_and_scale(self):
        source = Image.new("RGB", (4000,6000),(220,110,15))
        clean, keep = Q["cleaned_garment"](source)
        self.assertEqual(clean.size,source.size)
        self.assertIsNone(ImageChops.multiply(ImageChops.difference(clean,source),keep.convert("RGB")).getbbox())
        self.assertEqual(clean.getpixel((2000,3000)),(220,110,15))
        self.assertEqual(clean.getpixel((3000,300)),(255,255,255))

    def test_unrun_contact_sheet_has_no_fabricated_results(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            sheet = Q["comparison"](directory)
            self.assertEqual(sheet.size,(1536,540))
            self.assertEqual(sheet.getpixel((100,300)),(221,221,221))

    def test_helper_has_no_top_level_execution(self):
        tree = ast.parse((ROOT / "notebooks/catvton_quality_experiments.py").read_text())
        for node in tree.body:
            self.assertIsInstance(node,(ast.Expr,ast.Import,ast.ImportFrom,ast.Assign,ast.FunctionDef))
            if isinstance(node,ast.Expr):
                self.assertIsInstance(node.value,ast.Constant)

    def test_sequence_stops_after_failure(self):
        import json
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Q["require_previous_completed"](root, "A")
            with self.assertRaisesRegex(AssertionError, "Run A first"):
                Q["require_previous_completed"](root, "B")
            (root / "A-run").mkdir()
            record = root / "A-run/metrics.json"
            record.write_text(json.dumps({"status": "failed"}))
            with self.assertRaisesRegex(AssertionError, "did not complete"):
                Q["require_previous_completed"](root, "B")
            record.write_text(json.dumps({"status": "completed"}))
            with self.assertRaisesRegex(AssertionError, "result is missing"):
                Q["require_previous_completed"](root, "B")
            Image.new("RGB",(2,2)).save(root / "A-run/result.png")
            Q["require_previous_completed"](root, "B")
            with self.assertRaisesRegex(AssertionError, "Run B first"):
                Q["require_previous_completed"](root, "C")

    def test_each_case_contains_exact_inputs_and_configuration(self):
        import json
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for file in ("person.png","garment-clean.png","C-mask.png"):
                Image.new("RGB",(3,3),"orange").save(root/file)
            output = root / "C-run"
            output.mkdir()
            Q["archive_case_inputs"](root,output,{"garment":"garment-clean.png","mask":"C-mask.png"})
            self.assertEqual((output/"garment.png").read_bytes(),(root/"garment-clean.png").read_bytes())
            self.assertEqual((output/"mask.png").read_bytes(),(root/"C-mask.png").read_bytes())
            self.assertEqual((output/"person.png").read_bytes(),(root/"person.png").read_bytes())
            self.assertEqual(json.loads((output/"configuration.json").read_text()),Q["CONFIG"])


if __name__ == "__main__":
    unittest.main()
