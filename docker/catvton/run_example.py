"""One official example: orchestration/measurements only, no custom model or mask.

The three worker processes isolate online checkpoint preparation from offline
model loading. Importing this module never downloads files or touches a GPU.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
SOURCE = Path("/opt/catvton")
GIB = 1024 ** 3


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_digest(path, algorithm="sha256"):
    h = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1()
    if algorithm == "git-sha1":
        h.update(f"blob {path.stat().st_size}\0".encode())
    elif algorithm != "sha256":
        raise ValueError(f"Unsupported checksum: {algorithm}")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_file(path, specification):
    if not path.is_file() or path.stat().st_size != specification["size"]:
        raise RuntimeError(f"Missing file or wrong size: {path}")
    if file_digest(path, specification["algorithm"]) != specification["digest"]:
        raise RuntimeError(f"Checkpoint checksum mismatch: {path}; no automatic retry")


def status(run, state, stage, next_action):
    event = dict(utc=datetime.now(timezone.utc).isoformat(), run_id=run.name,
                 candidate="CatVTON", state=state, stage=stage, next_action=next_action)
    with (run / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")
    write_json(run / "status.json", event)
    print(f"[{state}] {run.name} / {stage}: {next_action}", flush=True)


def memory(torch):
    free, total = torch.cuda.mem_get_info(0)
    ram = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.split(":")[0] in ("MemTotal", "MemAvailable"):
            ram[line.split(":")[0] + "_gib"] = int(line.split()[1]) / 1024 ** 2
    return dict(gpu_free_gib=free / GIB, gpu_total_gib=total / GIB,
                allocated_gib=torch.cuda.memory_allocated(0) / GIB,
                reserved_gib=torch.cuda.memory_reserved(0) / GIB, **ram)


@contextmanager
def measure(run, name, torch):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)
    before = memory(torch)
    start = time.perf_counter()
    succeeded = False
    try:
        yield
        torch.cuda.synchronize()
        succeeded = True
    finally:
        # Preserve the original traceback even if the CUDA context is damaged.
        record = dict(seconds=time.perf_counter() - start, succeeded=succeeded, before=before)
        try:
            record.update(after=memory(torch),
                          peak_allocated_gib=torch.cuda.max_memory_allocated(0) / GIB,
                          peak_reserved_gib=torch.cuda.max_memory_reserved(0) / GIB)
        except Exception as error:
            record["measurement_error"] = repr(error)
        write_json(run / f"{name}-metrics.json", record)


def preflight(run):
    from verify_lock import verify
    verify(HERE)
    import torch
    import torchvision
    import cv2
    import detectron2._C
    import densepose
    from model.cloth_masker import AutoMasker
    from model.pipeline import CatVTONPipeline

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU; no CPU or multi-GPU fallback")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    info = dict(python=sys.version, torch=torch.__version__, torchvision=torchvision.__version__,
                opencv=cv2.__version__, cuda=torch.version.cuda, gpu=props.name,
                capability=list(torch.cuda.get_device_capability(0)), memory=memory(torch))
    write_json(run / "environment.json", info)
    subprocess.run(["nvidia-smi"], check=True)
    if "4090" not in props.name or info["capability"] != [8, 9]:
        raise RuntimeError(f"This image targets RTX 4090 / SM 8.9, found {props.name}")
    if info["memory"]["gpu_total_gib"] < 22 or info["memory"]["gpu_free_gib"] < 20:
        raise RuntimeError("Expected a 24 GB-class GPU with at least 20 GiB currently free")
    if info["memory"]["MemAvailable_gib"] < 12:
        raise RuntimeError("Less than 12 GiB system RAM available; stop before model loading")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Official BF16 configuration is not supported on this GPU")
    x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
    if not torch.isfinite(x @ x).all().item():
        raise RuntimeError("BF16 GPU calculation failed")
    boxes = torch.tensor([[0., 0., 10., 10.]], device="cuda")
    torchvision.ops.nms(boxes, torch.ones(1, device="cuda"), 0.5)
    # Exercise the official SCHP extension; importing alone is not GPU validation.
    from model.SCHP.modules import InPlaceABNSync
    bn = InPlaceABNSync(4).cuda().eval()
    with torch.no_grad():
        y = bn(torch.randn(1, 4, 8, 8, device="cuda"))
        if not torch.isfinite(y).all().item():
            raise RuntimeError("Official SCHP native GPU operation failed")
    torch.cuda.synchronize()
    print("Preflight passed; no model weights loaded.")


def prepare_checkpoints(run, manifest):
    from huggingface_hub import hf_hub_download
    cache = Path(os.environ["HF_HUB_CACHE"])
    cache.mkdir(parents=True, exist_ok=True)
    total = sum(f["size"] for m in manifest["models"].values() for f in m["files"].values())
    # Conservative: enough for a complete download plus temporary files, even
    # when a partly populated cache exists. Do not delete existing checkpoints.
    if shutil.disk_usage(cache).free < total + 2 * GIB:
        raise RuntimeError("Insufficient cache disk space (need about 8 GiB free)")
    resolved = {}
    for key, model in manifest["models"].items():
        for filename, spec in model["files"].items():
            path = Path(hf_hub_download(repo_id=model["repo"], filename=filename,
                                      revision=model["revision"], cache_dir=str(cache)))
            validate_file(path, spec)
        snapshot = cache / ("models--" + model["repo"].replace("/", "--")) / "snapshots" / model["revision"]
        resolved[key] = str(snapshot)
        status(run, "checkpointed", "download:" + key, "Verified frozen checkpoint files")
    # The upstream pipeline hardcodes this repo without a revision argument.
    # Bind its default ref in OUR dedicated cache, then use a fresh offline
    # process. No pipeline monkeypatch or moving online 'main' resolution.
    vae = manifest["models"]["vae"]
    ref = cache / ("models--" + vae["repo"].replace("/", "--")) / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(vae["revision"], encoding="utf-8")
    write_json(run / "checkpoints.json", resolved)


def run_inference(run, manifest):
    import torch
    import numpy as np
    from PIL import Image
    from diffusers.image_processor import VaeImageProcessor
    from model.cloth_masker import AutoMasker, vis_mask
    from model.pipeline import CatVTONPipeline
    from utils import resize_and_crop, resize_and_padding

    resolved = read_json(run / "checkpoints.json")
    for key, model in manifest["models"].items():
        for filename, spec in model["files"].items():
            validate_file(Path(resolved[key]) / filename, spec)
    example = manifest["example"]
    for role in ("person", "garment"):
        path = SOURCE / example[role]
        if file_digest(path, "git-sha1") != example[role + "_git_sha1"]:
            raise RuntimeError(f"Official example changed: {path}")
    config = manifest["generation"]
    current_memory = memory(torch)
    write_json(run / "before-model-load.json", current_memory)
    if current_memory["gpu_free_gib"] < 20 or current_memory["MemAvailable_gib"] < 12:
        raise RuntimeError("Memory availability changed since preflight; stop before model loading")
    with measure(run, "model-load", torch):
        pipeline = CatVTONPipeline(
            base_ckpt=resolved["base"], attn_ckpt=resolved["catvton"],
            attn_ckpt_version=config["attention_version"], weight_dtype=torch.bfloat16,
            use_tf32=config["tf32"], device="cuda", compile=False, skip_safety_check=False)
        automasker = AutoMasker(densepose_ckpt=str(Path(resolved["catvton"]) / "DensePose"),
                               schp_ckpt=str(Path(resolved["catvton"]) / "SCHP"), device="cuda")
    status(run, "checkpointed", "model-load", "Models loaded; preparing official automatic mask")
    size = (config["width"], config["height"])
    person = resize_and_crop(Image.open(SOURCE / example["person"]).convert("RGB"), size)
    garment = resize_and_padding(Image.open(SOURCE / example["garment"]).convert("RGB"), size)
    person.save(run / "person.png")
    garment.save(run / "garment.png")
    with measure(run, "automatic-mask", torch):
        maps = automasker(person, example["category"])
    for name, image in maps.items():
        image.save(run / f"automatic-{name}.png")
    # Upstream DensePose can swallow a detection exception and return a blank
    # map. Reject that outcome rather than generating with a silent fallback.
    for name in ("densepose", "schp_atr", "schp_lip", "mask"):
        values = np.asarray(maps[name])
        if values.ndim != 2 or np.unique(values).size < 2:
            raise RuntimeError(f"Invalid or empty official {name} map; inspect saved maps")
    if maps["mask"].size != person.size:
        raise RuntimeError("Automatic mask does not match prepared person dimensions")
    processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False,
                                  do_binarize=True, do_convert_grayscale=True)
    mask = processor.blur(maps["mask"], blur_factor=config["mask_blur_factor"])
    mask.save(run / "mask-for-inference.png")
    preview = Image.new("RGB", (size[0] * 3, size[1]))
    for index, image in enumerate((person, maps["mask"].convert("RGB"), vis_mask(person, mask))):
        preview.paste(image, (index * size[0], 0))
    preview.save(run / "mask-preview.png")
    status(run, "checkpointed", "automatic-mask", "Mask saved; generating one official example")
    # Global RNG is also used by upstream VAE sampling. Record the explicit
    # extra seed, rather than claiming bit-for-bit parity with a Gradio session.
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    generator = torch.Generator(device="cuda").manual_seed(config["seed"])
    with measure(run, "inference", torch):
        result = pipeline(image=person, condition_image=garment, mask=mask,
                          num_inference_steps=config["steps"], guidance_scale=config["guidance_scale"],
                          height=size[1], width=size[0], eta=config["eta"], generator=generator)[0]
    result.save(run / "result.png")
    comparison = Image.new("RGB", (size[0] * 4, size[1]))
    for index, image in enumerate((person, vis_mask(person, mask), garment, result)):
        comparison.paste(image, (index * size[0], 0))
    comparison.save(run / "comparison.png")
    # The reference checker may return its NSFW placeholder. Keep it as evidence
    # but never call that a successful try-on image or automatically change seed.
    placeholder = Image.open(SOURCE / "resource/img/NSFW.jpg").resize(size)
    if np.array_equal(np.asarray(result), np.asarray(placeholder)):
        raise RuntimeError("Official safety checker returned its placeholder; result retained, no retry")
    write_json(run / "artifacts.json", {p.name: file_digest(p) for p in run.glob("*.png")})
    print("Image saved. Visual mask/identity/garment-quality review is still required.")


def worker(args):
    run = Path(args.run)
    manifest = read_json(run / "configuration.json")
    # DensePose writes temporary images relative to cwd; isolate each run.
    os.chdir(run)
    try:
        if args.worker == "preflight":
            preflight(run)
        elif args.worker == "download":
            prepare_checkpoints(run, manifest)
        else:
            run_inference(run, manifest)
    except BaseException:
        (run / f"{args.worker}-traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def supervise(args):
    import fcntl  # Linux container only; no work occurs during local import/tests.
    root = Path(args.storage).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".execution.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another example is using this persistent storage; stop") from error
        previous = None
        if args.recover:
            if not args.execute or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{8}", args.recover):
                raise ValueError("Recovery needs --execute and an exact prior run ID, not a path")
            previous = root / "runs" / args.recover
            saved = read_json(previous / "status.json")
            if read_json(previous / "configuration.json") != read_json(HERE / "manifest.json"):
                raise RuntimeError("Recovery configuration changed; do not combine runs")
            if saved["state"] == "completed":
                if saved["stage"] == "example":
                    artifacts = read_json(previous / "artifacts.json")
                    for filename, digest in artifacts.items():
                        if file_digest(previous / filename) != digest:
                            raise RuntimeError("Completed artifacts changed; investigate instead of rerunning")
                    print(f"Already completed: {previous}. No duplicate inference or overwrite.")
                    return
                raise RuntimeError("Prior run was only a preflight; use --execute without --recover")
        run = root / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
        run.mkdir(parents=True, exist_ok=False)
        manifest = read_json(HERE / "manifest.json")
        write_json(run / "configuration.json", manifest)
        for filename in ("build-freeze.txt", "build-os-packages.txt", "requirements.lock"):
            shutil.copy2(HERE / filename, run / filename)
        env = os.environ.copy()
        env["HF_HOME"] = str(root / "cache" / "huggingface")
        env["HF_HUB_CACHE"] = str(root / "cache" / "huggingface" / "hub")
        status(run, "queued", "example" if args.execute else "check", "Starting preflight; no retries")
        if previous:
            write_json(run / "recovery.json", {"previous_run": previous.name, "policy": "reuse verified cache; new image attempt"})
            status(run, "recovered", "example", "Prior evidence preserved; no mid-denoising resume")
        try:
            for phase in (["preflight", "download", "inference"] if args.execute else ["preflight"]):
                status(run, "started", phase, "See run.log for progress")
                env["HF_HUB_OFFLINE"] = "1" if phase != "download" else "0"
                env["TRANSFORMERS_OFFLINE"] = "1" if phase != "download" else "0"
                with (run / "run.log").open("a", encoding="utf-8") as log:
                    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                             "--worker", phase, "--run", str(run)],
                                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True, bufsize=1)
                    try:
                        for line in proc.stdout:
                            print(line, end="", flush=True)
                            log.write(line)
                            log.flush()
                        code = proc.wait()
                    except BaseException:
                        proc.terminate()
                        proc.wait()
                        raise
                if code != 0:
                    raise RuntimeError(f"{phase} worker exited {code}; see run.log / traceback; no retry")
                status(run, "checkpointed", phase, "Stage completed and artifacts persisted")
            status(run, "completed", "example" if args.execute else "check",
                   "Inspect result and mask; no quality claim" if args.execute else "Preflight only; inference not run")
        except BaseException:
            (run / "supervisor-traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
            status(run, "failed", "run", "Preserve this directory and investigate; do not reinstall or rerun blindly")
            raise
        finally:
            # No model weights in the ZIP. Partial artifacts are exported too.
            archive = shutil.make_archive(str(run), "zip", root_dir=run)
            print(f"Persistent artifacts: {run}\nDownload archive: {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Imports/native GPU checks only; no weights")
    mode.add_argument("--execute", action="store_true", help="Explicitly download weights and run ONE example")
    parser.add_argument("--storage", default="/workspace/catvton")
    parser.add_argument("--recover", help="Explicit recovery from an interrupted run ID; completed outputs are not rerun")
    parser.add_argument("--worker", choices=("preflight", "download", "inference"), help=argparse.SUPPRESS)
    parser.add_argument("--run", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    elif args.check or args.execute:
        supervise(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
