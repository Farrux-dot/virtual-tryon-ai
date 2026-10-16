"""Pinned CatVTON loading verification only. No installer or inference runner.

Large downloads and GPU loading require separate explicit calls from the notebook.
Model construction runs in an offline child process, then releases its GPU memory.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

CODE_SHA = "7818397f25613beedb3d861a34769f607cfcf3b1"
# Public HF revision metadata checked 2026-10-16. Small files use Git blob SHA1;
# LFS model files use SHA256. Actual SHA256 is recorded for every downloaded file.
MODELS = {
    "catvton": {"repo": "zhengchong/CatVTON", "revision": "2969fcf85fe62f2036605716f0b56f0b81d01d79",
        "license": "cc-by-nc-sa-4.0", "files": {
            "mix-48k-1024/attention/model.safetensors": [198303368, "sha256", "a1fc093f1b6744623079e6f4e7313411f524e388c4b7467df1e0e7f577cba23a"]}},
    "base": {"repo": "booksforcharlie/stable-diffusion-inpainting", "revision": "d260cf3646fe94c6d5d70820b77512f836d7cce2",
        "license": "creativeml-openrail-m", "files": {
            "scheduler/scheduler_config.json": [313, "git-blob-sha1", "3a6a9a51b8ea8eb2b0c55e2811e608f2eca3ffd2"],
            "unet/config.json": [748, "git-blob-sha1", "432f2ef043de459ffb66e7e49d22131fc596a5d5"],
            "unet/diffusion_pytorch_model.bin": [3438412325, "sha256", "af4e22eecaca7a1c5dd849f51924effdccc1f765141e898c323b775cc80a43b3"]}},
    "vae": {"repo": "stabilityai/sd-vae-ft-mse", "revision": "31f26fdeee1355a5c34592e401dd41e45d25a493",
        "license": "mit", "files": {
            "config.json": [547, "git-blob-sha1", "0db26717579be63eb0ddbf15b43faa43700dfe5a"],
            "diffusion_pytorch_model.safetensors": [334643276, "sha256", "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815"]}}
}


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def event(root, name, status, **details):
    item = dict(run_id=Path(root).name, utc=datetime.now(timezone.utc).isoformat(), stage=name, status=status, **details)
    with (Path(root)/"events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(item) + "\n")
    print(f"[{status}] {item['run_id']} / {name}", details, flush=True)


def new_run(parent="/kaggle/working"):
    root = Path(parent)/("catvton-load-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    event(root, "loading-verification", "queued", next_action="Validate prior evidence before downloads.")
    return root


@contextmanager
def stage(root, name):
    root = Path(root)
    record = root/("stage-" + name + ".json")
    for previous in root.glob("stage-*.json"):
        if read(previous)["status"] in ("started", "failed"):
            raise RuntimeError("Prior failure/interruption: export logs and stop; do not retry automatically.")
    if record.exists():
        raise RuntimeError("Stage already completed; do not rerun or overwrite its evidence.")
    save(record, {"status":"started"})
    event(root, name, "started")
    try:
        yield
    except BaseException as exc:
        (root/(name + "-traceback.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        save(record, {"status":"failed", "error":repr(exc)})
        event(root, name, "failed", error=repr(exc), next_action="Export logs; no automatic retry or package changes.")
        raise
    else:
        save(record, {"status":"completed"})
        event(root, name, "completed", next_action="Export evidence before disconnecting.")


def source_revision(repo):
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"], text=True)
    if sha != CODE_SHA or dirty.strip():
        raise RuntimeError("Expected clean pinned CatVTON source. Do not modify or replace the checkout.")
    return sha


def verify_versions(versions):
    for name, expected in versions.items():
        actual = metadata.version(name)
        if actual != expected:
            raise RuntimeError(f"Environment changed: {name} expected {expected}, found {actual}. No packages changed.")


def preflight(root, diagnostic_root, repo):
    """Reuse actual prior passes, but recheck current versions/source."""
    root, diagnostic_root, repo = Path(root), Path(diagnostic_root), Path(repo).resolve()
    with stage(root, "01-preflight"):
        if list(diagnostic_root.glob("*-failed.json")) or list(diagnostic_root.glob("*-started.json")):
            raise RuntimeError("Diagnostics contain a failed/interrupted probe. Stop and review.")
        audit = read(diagnostic_root/"dependency-audit.json")
        if audit["blockers"] or audit["version_drift"]:
            raise RuntimeError("Prior dependency audit did not pass")
        if audit["pip_check_returncode"] not in (0,1) or (audit["pip_check_returncode"] and not audit["outside_declared_graph"]):
            raise RuntimeError("Unclassified pip check failure")
        for kind in ("cpu", "fp16"):
            if read(diagnostic_root/(kind + "-passed.json"))["status"] != "passed":
                raise RuntimeError("Missing successful " + kind + " evidence")
        fp16 = read(diagnostic_root/"fp16-passed.json")
        if "T4" not in fp16.get("gpu", "") or fp16.get("capability") != [7,5]:
            raise RuntimeError("Prior FP16 evidence is not for the expected T4")
        if read(diagnostic_root/"scope.json")["python"] != sys.version:
            raise RuntimeError("Python differs from the diagnostic interpreter. Run diagnostics for this environment first.")
        # All recorded packages, including optional imports, must remain unchanged.
        inventory = read(diagnostic_root/"inventory.json")
        verify_versions(inventory)
        from packaging.utils import canonicalize_name
        selected_names = {canonicalize_name(d.metadata["Name"]) for d in metadata.distributions()}
        if selected_names != set(inventory):
            raise RuntimeError("Package inventory changed since diagnostics. Reassess before loading.")
        source_revision(repo)
        save(root/"run.json", {"diagnostic_root":str(diagnostic_root.resolve()), "repo":str(repo),
             "source_revision":CODE_SHA, "python":sys.version, "inventory":inventory,
             "models":MODELS, "gpu_index":0, "dtype":"float16", "batch_size":1,
             "skip_safety_check":True, "compile":False, "tf32":False,
             "note":"No images processed; batch_size is the future experiment contract.",
             "prior_outside_conflicts":audit["outside_declared_graph"]})
        for name in ("dependency-audit.json", "cpu-passed.json", "fp16-passed.json"):
            shutil.copyfile(diagnostic_root/name, root/("prior-"+name))
        event(root, "diagnostic-evidence", "recovered", next_action="Prior passes reused; actual loading still unverified.")


def verify_file(path, expected):
    """Stream checksums without loading multi-GB weights into RAM."""
    path = Path(path)
    size, algorithm, digest = expected
    if path.stat().st_size != size:
        raise RuntimeError("Wrong checkpoint size: " + str(path))
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(b"blob " + str(size).encode() + b"\0")
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            sha256.update(chunk)
            blob.update(chunk)
    actual = sha256.hexdigest() if algorithm == "sha256" else blob.hexdigest()
    if actual != digest:
        raise RuntimeError("Checkpoint checksum mismatch: " + str(path))
    return {"size":size, "sha256":sha256.hexdigest(), "verified_algorithm":algorithm, "verified_digest":actual}


def download(root, *, approved=False):
    """Only six allowlisted files (~3.97 GB); never install dependencies."""
    if not approved:
        raise PermissionError("Confirm the model download cell before fetching weights.")
    root = Path(root)
    with stage(root, "02-download"):
        config = read(root/"run.json")
        verify_versions(config["inventory"])
        source_revision(config["repo"])
        cache = root.parent/"catvton-model-cache"
        if shutil.disk_usage(root).free < 8*2**30:
            raise RuntimeError("Need an 8 GiB free-disk safety margin; do not delete files automatically.")
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=False)
        manifest = {}
        for key, model in MODELS.items():
            info = api.model_info(model["repo"], revision=model["revision"], files_metadata=True)
            if info.sha != model["revision"] or info.private or info.gated:
                raise RuntimeError("Revision or access changed for " + model["repo"] + "; stop, no token workaround.")
            manifest[key] = {"repo":model["repo"], "revision":info.sha, "public":True, "gated":False, "files":{}}
            snapshot = None
            for relative, expected in model["files"].items():
                event(root, "download-file", "started", model=key, file=relative)
                filename = Path(hf_hub_download(repo_id=model["repo"], filename=relative,
                    revision=model["revision"], cache_dir=str(cache), token=False))
                candidate = filename
                for _ in Path(relative).parts:
                    candidate = candidate.parent
                if candidate.name != model["revision"] or (snapshot is not None and candidate != snapshot):
                    raise RuntimeError("Unexpected Hugging Face snapshot layout")
                snapshot = candidate
                manifest[key]["files"][relative] = verify_file(filename, expected)
                event(root, "download-file", "checkpointed", model=key, file=relative)
            manifest[key]["path"] = str(snapshot)
            save(root/"checkpoints-partial.json", manifest)
        save(root/"checkpoints.json", manifest)
        return manifest


def verify_checkpoints(manifest):
    if set(manifest) != set(MODELS):
        raise RuntimeError("Incomplete checkpoint manifest")
    paths = {}
    for key, model in MODELS.items():
        item = manifest[key]
        if item["repo"] != model["repo"] or item["revision"] != model["revision"]:
            raise RuntimeError("Checkpoint revision mismatch: " + key)
        paths[key] = Path(item["path"])
        if paths[key].name != model["revision"] or set(item["files"]) != set(model["files"]):
            raise RuntimeError("Checkpoint snapshot/file set mismatch: " + key)
        for relative, expected in model["files"].items():
            actual = verify_file(paths[key]/relative, expected)
            if actual != item["files"][relative]:
                raise RuntimeError("Checkpoint manifest content changed: " + relative)
    return paths


def construct_pipeline(module, paths, dtype, records, attention_validator):
    """Temporary module-local loader adapters; do not edit upstream source.

    No global Diffusers patch: only this isolated CatVTON module sees proxies.
    Preserve architecture; force verified local files, FP16 and strict loading.
    """
    from types import SimpleNamespace
    from unittest.mock import patch
    original_vae = module.AutoencoderKL.from_pretrained
    original_unet = module.UNet2DConditionModel.from_pretrained
    original_scheduler = module.DDIMScheduler.from_pretrained
    original_attention = module.load_checkpoint_in_model

    def local_model(original, key, requested, kwargs, expected_request, subfolder, safe):
        if str(requested) != str(expected_request) or kwargs.get("subfolder") != subfolder:
            raise RuntimeError("Unexpected upstream model-loading request: " + key)
        options = dict(kwargs, local_files_only=True, torch_dtype=dtype,
                       use_safetensors=safe, output_loading_info=True, low_cpu_mem_usage=True)
        model, info = original(str(paths[key]), **options)
        records[key] = info
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError("Non-exact checkpoint loading: " + key + ": " + repr(info))
        return model

    def vae(requested, **kwargs):
        return local_model(original_vae, "vae", requested, kwargs, "stabilityai/sd-vae-ft-mse", None, True)

    def unet(requested, **kwargs):
        return local_model(original_unet, "base", requested, kwargs, paths["base"], "unet", False)

    def scheduler(requested, **kwargs):
        if str(requested) != str(paths["base"]) or kwargs != {"subfolder":"scheduler"}:
            raise RuntimeError("Unexpected scheduler path/options")
        return original_scheduler(str(paths["base"]), local_files_only=True, **kwargs)

    def attention(model, requested, **kwargs):
        expected = paths["catvton"]/"mix-48k-1024/attention"
        if Path(requested) != expected or kwargs:
            raise RuntimeError("Unexpected attention checkpoint/options")
        attention_validator(model, expected/"model.safetensors")
        result = original_attention(model, str(expected), strict=True)
        records["attention"] = {"strict":True, "keys":len(model.state_dict())}
        return result

    with patch.object(module, "AutoencoderKL", SimpleNamespace(from_pretrained=vae)), \
         patch.object(module, "UNet2DConditionModel", SimpleNamespace(from_pretrained=unet)), \
         patch.object(module, "DDIMScheduler", SimpleNamespace(from_pretrained=scheduler)), \
         patch.object(module, "load_checkpoint_in_model", attention):
        return module.CatVTONPipeline(base_ckpt=str(paths["base"]), attn_ckpt=str(paths["catvton"]),
            attn_ckpt_version="mix", weight_dtype=dtype, device="cuda:0", compile=False,
            skip_safety_check=True, use_tf32=False)


def memory():
    result = {}
    for filename, keys in (("/proc/meminfo", ("MemTotal:", "MemAvailable:")),
                           ("/proc/self/status", ("VmRSS:", "VmHWM:"))):
        if Path(filename).exists():
            for line in Path(filename).read_text().splitlines():
                if line.startswith(keys):
                    key, value, _ = line.split()
                    result[key.rstrip(":") + "_gib"] = int(value)/1024**2
    return result


def worker(root):
    """Fresh process with GPU0 only, HF offline and no inference call."""
    root = Path(root)
    metrics = {"status":"started", "model_loaded":False, "inference_run":False,
               "memory_before":memory(), "batch_size":1, "dtype":"float16"}
    torch = None
    records = {}
    started = None
    try:
        config = read(root/"run.json")
        verify_versions(config["inventory"])
        source_revision(config["repo"])
        paths = verify_checkpoints(read(root/"checkpoints.json"))
        sys.path.insert(0, config["repo"])
        import torch
        from model import pipeline as module
        from safetensors import safe_open
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible CUDA GPU")
        if "T4" not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0) != (7,5):
            raise RuntimeError("Expected Tesla T4; stop and review hardware")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        free, total = torch.cuda.mem_get_info(0)
        before = memory()
        metrics.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, torch=torch.__version__,
                       free_gpu_before_gib=free/2**30, total_gpu_gib=total/2**30, memory_before_load=before)
        save(root/"load-metrics.json", metrics)
        if free < 8*2**30:
            raise RuntimeError("Less than 8 GiB free VRAM; conservative safety margin failed")
        if before.get("MemAvailable_gib", 0) < 5:
            raise RuntimeError("Less than 5 GiB available system RAM; conservative safety margin failed")

        def validate_attention(model, filename):
            state = model.state_dict()
            with safe_open(str(filename), framework="pt", device="cpu") as checkpoint:
                if set(checkpoint.keys()) != set(state):
                    raise RuntimeError("Attention checkpoint keys do not exactly match the source architecture")
                for name, value in state.items():
                    if tuple(checkpoint.get_slice(name).get_shape()) != tuple(value.shape):
                        raise RuntimeError("Attention checkpoint shape mismatch: " + name)

        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize()
        started = time.perf_counter()
        pipeline = construct_pipeline(module, paths, torch.float16, records, validate_attention)
        torch.cuda.synchronize()
        metrics["load_seconds"] = time.perf_counter()-started
        for name in ("unet", "vae", "attn_modules"):
            parameters = list(getattr(pipeline, name).parameters())
            if not parameters or any(p.is_meta or p.device.type != "cuda" or p.device.index != 0 or p.dtype != torch.float16 for p in parameters):
                raise RuntimeError("Model parameters not fully materialized on GPU0 in FP16: " + name)
        metrics.update(status="completed", model_loaded=True,
                       scope="Constructor and placement verified only; no forward pass or generated image")
        print("MODEL LOAD VERIFIED. No inference run. Worker will exit and release the pipeline.", flush=True)
    except BaseException as exc:
        metrics.update(status="failed", error=repr(exc))
        if started is not None:
            metrics["elapsed_since_load_start_seconds"] = time.perf_counter()-started
        (root/"worker-traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        metrics["memory_after"] = memory()
        if torch is not None:
            try:
                if torch.cuda.is_initialized():
                    metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated(0)/2**30
                    metrics["peak_reserved_gib"] = torch.cuda.max_memory_reserved(0)/2**30
            except Exception as exc:
                metrics["memory_metric_error"] = repr(exc)
        save(root/"loading-info.json", records)
        save(root/"load-metrics.json", metrics)


def run_load(root, *, approved=False):
    if not approved:
        raise PermissionError("Confirm model-loading verification before running this cell.")
    root = Path(root)
    with stage(root, "03-load"):
        config = read(root/"run.json")
        verify_versions(config["inventory"])
        source_revision(config["repo"])
        if read(root/"stage-02-download.json")["status"] != "completed":
            raise RuntimeError("Verified download stage must complete first")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", USE_TF="0", USE_FLAX="0", PYTHONDONTWRITEBYTECODE="1",
                   TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
        started = time.monotonic()
        with (root/"load.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(root.resolve())],
                                     env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    with (root/"load-memory-samples.jsonl").open("a", encoding="utf-8") as samples:
                        samples.write(json.dumps(dict(seconds=time.monotonic()-started, **memory())) + "\n")
                    if time.monotonic()-started > 600:
                        raise TimeoutError("Loading worker exceeded 600 seconds; stop and inspect load.log")
                    time.sleep(1)
            finally:
                if child.poll() is None:
                    child.kill()  # Only this loading child, not the notebook kernel.
                    child.wait()
        print((root/"load.log").read_text(encoding="utf-8"))
        if child.returncode != 0:
            raise RuntimeError(f"Loading worker exited {child.returncode}; exact error in load.log/worker-traceback.txt")
        metrics = read(root/"load-metrics.json")
        if metrics.get("status") != "completed" or metrics.get("model_loaded") is not True or metrics.get("inference_run") is not False:
            raise RuntimeError("Worker did not confirm model-loading success")
        print(json.dumps(metrics, indent=2))
        return metrics


def export(root):
    import zipfile
    root = Path(root)
    target = root.parent/(root.name + "-" + uuid.uuid4().hex[:8] + ".zip")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in root.iterdir():
            if file.is_file() and file.suffix in (".json", ".jsonl", ".txt", ".log"):
                archive.write(file, file.name)
    event(root, "export", "checkpointed", archive=str(target), next_action="Download logs. Approval required before any image generation.")
    return target


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("Use the Kaggle model-loading notebook; this CLI is only its offline worker.")
    worker(sys.argv[2])
