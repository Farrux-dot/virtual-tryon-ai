"""Opt-in quality helpers. No installation, downloads or execution on import.
Read docs/CATVTON_OUTPUT_QUALITY_INVESTIGATION.md. Keep images outside Git.
"""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import random
import time
import traceback
import zipfile
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

SIZE = (768, 1024)
CODE_SHA = "7818397f25613beedb3d861a34769f607cfcf3b1"
REVISIONS = {
    "catvton": "2969fcf85fe62f2036605716f0b56f0b81d01d79",
    "base": "d260cf3646fe94c6d5d70820b77512f836d7cce2",
    "vae": "31f26fdeee1355a5c34592e401dd41e45d25a493",
}
PHOTO_HASHES = (
    "74640332d41ee7b02618ff1abe8fd31a3ae878f40dd4c9983de03279b439bc9e",
    "31b760218e424035f31f5ea3b959580f55cb3a5427c12822f2dc50faef1272d2",
)
BASELINE_ZIP_SHA = "f8360c5b7fd5d6ebb9ba93b112c1fb55a89106ec5b43e1198546a323d8d55787"
CONFIG = dict(seed=555, steps=50, guidance_scale=2.5, eta=1.0,
              width=768, height=1024, dtype="fp16", batch_size=1)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def crop_box(size):
    w, h = size
    tw, th = SIZE
    nw, nh = (w, w*th//tw) if w/h < tw/th else (h*tw//th, h)
    return ((w-nw)//2, (h-nh)//2, (w+nw)//2, (h+nh)//2)


def person_crop(image):
    return image.crop(crop_box(image.size)).resize(SIZE, Image.Resampling.LANCZOS)


def garment_pad(image):
    w, h = image.size
    tw, th = SIZE
    nw, nh = (w*th//h, th) if w/h < tw/th else (tw, h*tw//w)
    padded = Image.new("RGB", SIZE, "white")
    padded.paste(image.resize((nw, nh), Image.Resampling.LANCZOS), ((tw-nw)//2, (th-nh)//2))
    return padded


def projected_polygon(points):
    left, top, right, bottom = crop_box((2994, 4491))
    return [(round((x*2994/1280-left)*768/(right-left)),
             round((y*4491/1920-top)*1024/(bottom-top))) for x,y in points]


def proposed_mask(original):
    """B hypothesis: 8px allowance minus traced skin/trousers, no edge blur.
    Photo-specific candidate, NOT a validated segmentation improvement.
    """
    assert original.mode == "L" and original.size == SIZE
    protected = Image.new("L", SIZE, 0)
    polygons = [
        [(0,0),(1280,0),(1280,500),(780,526),(772,551),(753,580),(730,597),
         (706,607),(678,612),(648,611),(620,605),(597,596),(577,581),(565,564),(557,540),(0,500)],
        [(232,1095),(274,1106),(315,1114),(373,1124),(369,1210),(352,1320),
         (334,1430),(329,1495),(344,1545),(367,1597),(381,1747),(220,1775),(205,1190)],
        [(932,1117),(978,1114),(1024,1108),(1069,1098),(1085,1200),(1055,1380),
         (987,1560),(940,1725),(840,1750),(770,1685),(801,1616),(816,1590),
         (833,1565),(855,1539),(879,1513),(897,1471),(906,1415),(913,1350),
         (919,1285),(925,1223),(929,1168)],
        [(368,1606),(429,1613),(483,1614),(538,1610),(594,1606),(650,1605),
         (704,1609),(756,1615),(801,1621),(950,1740),(1280,1920),(0,1920),(290,1750)],
    ]
    for polygon in polygons:
        ImageDraw.Draw(protected).polygon(projected_polygon(polygon), fill=255)
    return ImageChops.subtract(original.filter(ImageFilter.MaxFilter(17)), protected), protected


def cleaned_garment(image):
    """Non-generative cutout; unchanged fabric pixels, canvas and scale.
    Removes hanger/hand without inventing occluded material. Review collar.
    """
    assert image.size == (4000, 6000)
    outline = [(287,979),(300,850),(307,724),(327,580),(361,468),(398,405),
               (462,389),(521,386),(550,380),(604,405),(800,401),(840,415),
               (911,427),(945,459),(975,528),(1004,604),(1025,721),(1045,847),
               (1078,996),(1004,1030),(935,1056),(934,1165),(930,1366),
               (918,1594),(907,1623),(862,1633),(795,1627),(707,1603),
               (623,1569),(546,1548),(451,1545),(371,1550),(334,1540),
               (331,1450),(315,1270),(305,1040),(311,998)]
    opening = [(553,398),(604,405),(798,416),(790,439),(740,436),(675,432),(610,425),(557,416)]
    keep = Image.new("L", image.size, 0)
    scale = lambda pts: [(round(x*image.width/1280), round(y*image.height/1920)) for x,y in pts]
    draw = ImageDraw.Draw(keep)
    draw.polygon(scale(outline), fill=255)
    draw.polygon(scale(opening), fill=0)
    return Image.composite(image, Image.new("RGB", image.size, "white"), keep), keep


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def require_previous_completed(root, case):
    """Approved A/B/C sequence stops after missing, interrupted or failed runs."""
    for previous in {"A": (), "B": ("A",), "C": ("A", "B"), "D": ()}[case]:
        directory = Path(root) / (previous + "-run")
        record = directory / "metrics.json"
        assert record.is_file(), f"Run {previous} first; do not skip a case."
        assert json.loads(record.read_text())["status"] == "completed", f"{previous} did not complete. Stop and report its error."
        assert (directory / "result.png").is_file(), f"{previous} result is missing. Stop."


def archive_case_inputs(root, output, spec):
    """Byte-identical copies make every experiment folder self-contained."""
    import shutil
    for source, target in [("person.png", "person.png"),
                           (spec["garment"], "garment.png"), (spec["mask"], "mask.png")]:
        shutil.copyfile(Path(root) / source, Path(output) / target)
    save_json(Path(output) / "configuration.json", CONFIG)


def prepare(person_path, garment_path, baseline_zip, output_dir):
    """CPU-only. New output directory required; never overwrite baseline."""
    p, g = rgb(person_path), rgb(garment_path)
    assert (p.size, g.size) == ((2994, 4491), (4000, 6000))
    assert (digest(p.tobytes()), digest(g.tobytes())) == PHOTO_HASHES, "Different source pixels; stop."
    archive = Path(baseline_zip).read_bytes()
    assert digest(archive) == BASELINE_ZIP_SHA, "Wrong baseline archive; stop."
    with zipfile.ZipFile(BytesIO(archive)) as z:
        a = Image.open(BytesIO(z.read("mask.png"))).convert("L")
        historical = Image.open(BytesIO(z.read("result.png"))).convert("RGB")
        old_metrics = json.loads(z.read("metrics.json"))
    assert a.size == SIZE
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    historical.save(root / "historical-A0.png")
    save_json(root / "historical-A0-metrics.json", old_metrics)
    b, protected = proposed_mask(a)
    clean, keep = cleaned_garment(g)
    person = person_crop(p)
    person.save(root / "person.png")
    garment_pad(g).save(root / "garment-original.png")
    garment_pad(clean).save(root / "garment-clean.png")
    keep.save(root / "garment-keep-region.png")
    protected.save(root / "protected-regions.png")
    manifest = {"code_sha": CODE_SHA, "model_revisions": REVISIONS,
                "config": CONFIG, "baseline_zip_sha256": BASELINE_ZIP_SHA,
                "source_rgb_sha256": list(PHOTO_HASHES),
                "rng_policy": "Reset Python, NumPy, Torch CPU/CUDA and dedicated generator to 555 before EACH case",
                "historical_replay": "Not bit-exact: historical global VAE RNG was not saved; normalized source PNGs absent from ZIP",
                "cases": {}}
    for name, mask, garment in [("A", a, "garment-original.png"),
                               ("B", b, "garment-original.png"),
                               ("C", b, "garment-clean.png")]:
        mask.save(root / (name + "-mask.png"))
        overlay = person.copy()
        overlay.paste(Image.new("RGB", SIZE, (0,180,220)), mask=mask.point(lambda v: round(v*0.3)))
        overlay.save(root / (name + "-mask-preview.png"))
        manifest["cases"][name] = {"mask": name + "-mask.png", "garment": garment,
                                   "status": "prepared_not_run"}
    manifest["cases"]["D"] = {"mask": "D-mask.png", "garment": "garment-original.png",
                               "status": "blocked_pending_automasker_compatibility_and_approval"}
    manifest["sha256"] = {f.name: digest(f.read_bytes()) for f in root.glob("*.png")}
    save_json(root / "manifest.json", manifest)
    print("[checkpointed] A/B/C candidate inputs prepared; D blocked. No GPU execution.")
    return root


def prepare_official_mask(root, weights_path, *, approved=False):
    """D only AFTER separate masking approval and reviewed compatible install.
    No installs/downloads. Run before loading try-on model to avoid co-residency.
    """
    if not approved:
        raise PermissionError("D automatic-mask inference is not approved.")
    from model.cloth_masker import AutoMasker
    from diffusers.image_processor import VaeImageProcessor
    import gc
    import torch
    root, weights = Path(root), Path(weights_path)
    assert weights.name == REVISIONS["catvton"], "Use the frozen CatVTON snapshot."
    for rel in ["DensePose/densepose_rcnn_R_50_FPN_s1x.yaml", "DensePose/model_final_162be9.pkl",
                "SCHP/exp-schp-201908301523-atr.pth", "SCHP/exp-schp-201908261155-lip.pth"]:
        assert (weights / rel).is_file(), "Missing masking assets: " + rel
    assert not (root / "D-mask.png").exists(), "Do not overwrite D mask."
    started = time.perf_counter()
    masker = AutoMasker(densepose_ckpt=str(weights / "DensePose"),
                        schp_ckpt=str(weights / "SCHP"), device="cuda")
    try:
        parsed = masker(rgb(root / "person.png"), "upper")
        processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False,
                                     do_binarize=True, do_convert_grayscale=True)
        mask = processor.blur(parsed["mask"], blur_factor=9)
        torch.cuda.synchronize()
        for name, image in parsed.items():
            image.save(root / ("D-" + name + "-raw.png"))
        mask.save(root / "D-mask.png")
        manifest = json.loads((root / "manifest.json").read_text())
        manifest["cases"]["D"]["status"] = "prepared_not_run"
        manifest["cases"]["D"]["mask_preprocessing_seconds"] = time.perf_counter()-started
        manifest["cases"]["D"]["masking_asset_hashes"] = {
            str(f.relative_to(weights)): digest(f.read_bytes())
            for part in ("DensePose", "SCHP") for f in (weights / part).rglob("*") if f.is_file()}
        manifest["sha256"]["D-mask.png"] = digest((root / "D-mask.png").read_bytes())
        save_json(root / "manifest.json", manifest)
    finally:
        del masker
        gc.collect()
        torch.cuda.empty_cache()
    print("[checkpointed] Official D mask prepared; review before try-on inference.")


def run_case(root, case, namespace, *, approved=False, inputs_reviewed=False):
    """Run exactly ONE case after human approval. No auto-loop or auto-retry."""
    if not approved or not inputs_reviewed:
        raise PermissionError("Experiment execution and input review must be approved first.")
    import numpy as np
    import torch
    import subprocess
    import sys
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    assert case in ("A", "B", "C", "D")
    require_previous_completed(root, case)
    spec = manifest["cases"][case]
    assert spec["status"] == "prepared_not_run", "Case not prepared; do not bypass D blocker."
    assert namespace["CODE_SHA"] == CODE_SHA and namespace["model_revisions"] == REVISIONS
    assert subprocess.check_output(["git", "-C", str(namespace["REPO"]), "rev-parse", "HEAD"], text=True).strip() == CODE_SHA
    for key, path_key in [("catvton", "attn_path"), ("base", "base_path")]:
        assert Path(namespace[path_key]).name == REVISIONS[key], "Checkpoint snapshot drift."
    pipeline = namespace["pipeline"]
    assert pipeline.weight_dtype == torch.float16 and "T4" in torch.cuda.get_device_name(0)
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    from importlib.metadata import version
    for package, expected in namespace["PINS"].items():
        assert version(package) == expected, "Dependency drift: " + package
    actual_vae_commit = pipeline.vae.config.get("_commit_hash")
    assert actual_vae_commit in (None, REVISIONS["vae"]), "Loaded VAE revision differs."
    previous = namespace.setdefault("_quality_pipeline_identity", id(pipeline))
    assert previous == id(pipeline), "Pipeline changed; start a separate comparison batch."
    for name in ("person.png", spec["garment"], spec["mask"]):
        assert digest((root/name).read_bytes()) == manifest["sha256"][name], "Input changed: " + name
    output = root / (case + "-run")
    output.mkdir(exist_ok=False)
    archive_case_inputs(root, output, spec)
    from datetime import datetime, timezone
    metrics = {"run_id": root.name + "-" + case, "started_utc": datetime.now(timezone.utc).isoformat(),
               "case": case, "status": "queued", "configuration": CONFIG,
               "model_revisions": REVISIONS, "code_sha": CODE_SHA,
               "rng_policy": manifest["rng_policy"], "input_sha256": {
                   name: manifest["sha256"][name] for name in ("person.png", spec["garment"], spec["mask"])},
               "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "cuda": torch.version.cuda, "vae_loaded_commit_metadata": pipeline.vae.config.get("_commit_hash"),
               "vae_revision_caveat": "Historical loader does not enforce VAE revision; use same loaded instance",
               "scores": {key: None for key in ("identity", "color_design", "body_proportions", "photorealism")},
               "visible_defects": None}
    save_json(output / "metrics.json", metrics)
    print("[queued]", root.name, case)
    person, garment = rgb(root / "person.png"), rgb(root / spec["garment"])
    with Image.open(root / spec["mask"]) as opened:
        mask = opened.convert("L")
    (output / "environment.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    started = time.perf_counter()
    try:
        random.seed(555)
        np.random.seed(555)
        torch.manual_seed(555)
        torch.cuda.manual_seed_all(555)
        generator = torch.Generator(device="cuda").manual_seed(555)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        metrics["status"] = "started"
        save_json(output / "metrics.json", metrics)
        print("[started]", root.name, case)
        started = time.perf_counter()
        result = pipeline(image=person, condition_image=garment, mask=mask,
                          num_inference_steps=50, guidance_scale=2.5, eta=1.0,
                          width=768, height=1024, generator=generator)[0]
        torch.cuda.synchronize()
        metrics["inference_seconds"] = time.perf_counter()-started
        result.save(output / "result.png")
        metrics["status"] = "completed"
    except BaseException as exc:
        metrics.update(status="failed", error=repr(exc), elapsed_until_error_seconds=time.perf_counter()-started)
        (output / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        metrics["finished_utc"] = datetime.now(timezone.utc).isoformat()
        metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated()/2**30
        metrics["peak_reserved_gib"] = torch.cuda.max_memory_reserved()/2**30
        save_json(output / "metrics.json", metrics)
        print("["+metrics["status"]+"]", root.name, case, "Export private batch before disconnecting.")
    return output


def comparison(root):
    """Side-by-side contact sheet; missing results remain explicitly blank."""
    root = Path(root)
    sheet = Image.new("RGB", (4*384, 540), "#dddddd")
    draw = ImageDraw.Draw(sheet)
    for i, case in enumerate("ABCD"):
        file = root / (case+"-run") / "result.png"
        draw.text((i*384+8, 8), case+(" - completed" if file.exists() else " - NOT RUN"), fill="black")
        if file.exists():
            sheet.paste(rgb(file).resize((384,512)), (i*384,28))
    return sheet
