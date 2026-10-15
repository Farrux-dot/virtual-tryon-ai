"""Paste this ENTIRE file into one Colab cell AFTER step 6, instead of step 7.

This is a hand-traced, photo-specific evaluation mask, not an automatic segmenter.
No installs, downloads, model calls, or changes to the person/garment photographs.
Coordinates use a 1280x1920 reference view of the supplied 2994x4491 photo.
"""
from pathlib import Path
import hashlib
import json
from PIL import Image, ImageChops, ImageDraw, ImageOps

SOURCE_SIZE = (2994, 4491)
SOURCE_RGB_SHA256 = "74640332d41ee7b02618ff1abe8fd31a3ae878f40dd4c9983de03279b439bc9e"
TRACE = [
    # Neckline: follow the fabric/skin boundary, not the base of the beard.
    (557, 549), (562, 571), (574, 590), (595, 605), (620, 615),
    (649, 621), (678, 622), (708, 617), (736, 606), (758, 586),
    (774, 562), (782, 534),
    # Viewer-right shoulder and sleeve, then the cuff ABOVE the bare arm.
    (807, 545), (840, 564), (883, 585), (925, 608), (964, 633),
    (1002, 661), (1033, 700), (1054, 750), (1071, 811),
    (1088, 878), (1108, 944), (1123, 1005), (1141, 1078),
    (1104, 1090), (1067, 1100), (1024, 1108), (978, 1114), (932, 1117),
    # Torso side beside the arm; turn around the overlapping right hand.
    (929, 1168), (925, 1223), (919, 1285), (913, 1350),
    (906, 1415), (897, 1471), (879, 1513), (855, 1539),
    (833, 1565), (816, 1590), (801, 1616),
    # Hem, staying above jeans and outside the hands.
    (756, 1610), (704, 1604), (650, 1600), (594, 1601),
    (538, 1605), (483, 1609), (429, 1608), (368, 1601),
    # Viewer-left hand/arm boundary up to the underarm.
    (360, 1572), (347, 1544), (336, 1517), (330, 1488),
    (332, 1455), (341, 1409), (351, 1360), (365, 1292),
    (379, 1227), (392, 1167), (403, 1100), (413, 1034), (420, 982),
    # Inner sleeve edge and cuff, excluding the bare left forearm.
    (410, 1024), (397, 1075), (380, 1123), (355, 1121),
    (315, 1114), (274, 1106), (232, 1095), (197, 1083), (170, 1071),
    # Outer sleeve and shoulder back to the neckline.
    (191, 1019), (214, 958), (237, 893), (259, 829), (279, 769),
    (301, 716), (328, 682), (359, 658), (401, 636),
    (445, 614), (488, 591), (530, 569), (550, 552),
]


def crop_box(source_size, target_size):
    """Match pinned CatVTON utils.resize_and_crop integer crop arithmetic."""
    w, h = source_size
    tw, th = target_size
    if w / h < tw / th:
        nw, nh = w, w * th // tw
    else:
        nw, nh = h * tw // th, h
    return ((w - nw) // 2, (h - nh) // 2, (w + nw) // 2, (h + nh) // 2)


def build_preset_mask(source_size=SOURCE_SIZE, target_size=(768, 1024)):
    assert tuple(source_size) == SOURCE_SIZE, "This trace is only for the supplied person photo."
    left, top, right, bottom = crop_box(source_size, target_size)
    tw, th = target_size
    # Supersampled vector rasterization gives smooth geometry without a wide blur
    # that spills the mask onto skin. Final mask is binary for CatVTON.
    scale = 4
    projected = [((x * source_size[0] / 1280 - left) * tw / (right - left),
                  (y * source_size[1] / 1920 - top) * th / (bottom - top))
                 for x, y in TRACE]
    canvas = Image.new("L", (tw * scale, th * scale), 0)
    ImageDraw.Draw(canvas).polygon([(round(x * scale), round(y * scale)) for x, y in projected], fill=255)
    mask = canvas.resize(target_size, Image.Resampling.LANCZOS).point(lambda v: 255 if v >= 128 else 0)
    assert mask.getbbox(), "Unexpected empty mask."
    return mask


def apply_preset_to_colab(namespace):
    assert namespace.get("IMAGES_CONFIRMED"), "Run step 6 first; confirm the person and garment previews."
    assert "person_path" in namespace and "person_image" in namespace, "The current person image is missing; run step 6."
    with Image.open(namespace["person_path"]) as opened:
        source = ImageOps.exif_transpose(opened).convert("RGB")
    assert source.size == SOURCE_SIZE, "Different person-photo dimensions. The old mask has NOT been changed."
    assert hashlib.sha256(source.tobytes()).hexdigest() == SOURCE_RGB_SHA256, "Different image pixels. The old mask has NOT been changed."
    prepared = namespace["person_image"]
    assert prepared.size == (768, 1024), "This first-test preset expects 768x1024."
    expected = source.crop(crop_box(source.size, prepared.size)).resize(prepared.size, Image.Resampling.LANCZOS)
    assert ImageChops.difference(expected, prepared.convert("RGB")).getbbox() is None, "The person crop has changed; refusing a misaligned mask."
    new_mask = build_preset_mask(source.size, prepared.size)
    mask_file = Path(namespace["person_path"]).parent / "person-specific-mask.png"
    new_mask.save(mask_file)
    provenance = {"method": "assistant_traced_photo_specific_polygon", "source_rgb_sha256": SOURCE_RGB_SHA256,
                  "source_size": list(source.size), "target_size": list(prepared.size),
                  "crop_box": list(crop_box(source.size, prepared.size)), "reference_size": [1280, 1920],
                  "polygon": TRACE, "blur": 0, "mask_sha256": hashlib.sha256(mask_file.read_bytes()).hexdigest()}
    mask_file.with_suffix(".json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    if "DIAG" in namespace:
        (namespace["DIAG"] / "person-specific-mask.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    # Preserve the prior mask for recovery. Never alter the model or input photos.
    namespace["previous_mask_image"] = namespace.get("mask_image")
    namespace["mask_image"] = new_mask
    from IPython.display import display
    preview = prepared.copy()
    preview.paste(Image.new("RGB", prepared.size, (0, 180, 220)), mask=new_mask.point(lambda v: round(v * 0.25)))
    display(preview.resize((384, 512)))
    print("MASK READY: blue tint marks only the replacement region. This is NOT a generated try-on.")
    print("Saved:", mask_file, "— no model inference, installation or restart performed.")


if "person_image" in globals():
    apply_preset_to_colab(globals())
elif __name__ == "__main__":
    print("Paste this entire file into one Colab code cell after step 6, instead of step 7.")
