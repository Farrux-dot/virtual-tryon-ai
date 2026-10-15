"""Offline tests for the photo-specific vector mask; no customer images in Git."""
from pathlib import Path
import runpy
import tempfile
import unittest
from PIL import Image

MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "notebooks/preset_person_mask_cell.py"),
                        run_name="preset_mask_test")


class PersonMaskTests(unittest.TestCase):
    def test_matches_upstream_integer_center_crop(self):
        self.assertEqual(MODULE["crop_box"]((2994, 4491), (768, 1024)), (0, 249, 2994, 4241))
        self.assertEqual(MODULE["crop_box"]((2000, 1000), (768, 1024)), (625, 0, 1375, 1000))

    def test_binary_nonempty_mask_and_skin_landmarks(self):
        mask = MODULE["build_preset_mask"]()
        self.assertEqual(mask.mode, "L")
        self.assertEqual(mask.size, (768, 1024))
        self.assertEqual([i for i, count in enumerate(mask.histogram()) if count], [0, 255])
        self.assertGreater(mask.histogram()[255], 200_000)
        self.assertLess(mask.histogram()[255], 300_000)
        def at(x, y):
            return mask.getpixel((round(x * 2994 / 1280 * 768 / 2994),
                                  round((y * 4491 / 1920 - 249) * 1024 / 3992)))
        for point in ((640, 550), (640, 350), (280, 1350), (990, 1300), (290, 1650), (860, 1650), (640, 1750)):
            self.assertEqual(at(*point), 0, f"Skin/background landmark covered: {point}")
        for point in ((640, 800), (640, 1200), (640, 1550), (300, 1000), (1020, 1000)):
            self.assertEqual(at(*point), 255, f"Shirt landmark not covered: {point}")

    def test_other_dimensions_rejected(self):
        with self.assertRaisesRegex(AssertionError, "only for the supplied"):
            MODULE["build_preset_mask"]((1280, 1920))

    def test_wrong_photo_preserves_existing_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "different-person.png"
            Image.new("RGB", (2994, 4491), "white").save(path)
            old_mask = object()
            namespace = {"IMAGES_CONFIRMED": True, "person_path": path,
                         "person_image": Image.new("RGB", (768, 1024)), "mask_image": old_mask}
            with self.assertRaisesRegex(AssertionError, "Different image pixels"):
                MODULE["apply_preset_to_colab"](namespace)
            self.assertIs(namespace["mask_image"], old_mask)
            self.assertFalse((Path(directory) / "person-specific-mask.png").exists())


if __name__ == "__main__":
    unittest.main()
