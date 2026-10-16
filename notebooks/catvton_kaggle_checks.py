"""No installers, weight downloads, model loads or inference. Import is inert."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import time
import uuid

CODE_SHA = "7818397f25613beedb3d861a34769f607cfcf3b1"
EXPECTED = {"torch": "2.11.0+cu128", "torchvision": "0.26.0+cu128",
            "diffusers": "0.40.0", "transformers": "5.16.1",
            "accelerate": "1.14.0", "huggingface-hub": "1.29.0",
            "numpy": "2.1.3", "pillow": "12.3.0"}
ROOTS = tuple(EXPECTED) + ("safetensors", "tokenizers", "tqdm", "packaging", "ipython", "ipykernel")


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def event(root, stage, status, **details):
    item = dict(run_id=Path(root).name, utc=datetime.now(timezone.utc).isoformat(), stage=stage, status=status, **details)
    with (Path(root) / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item) + "\n")
    print(f"[{status}] {item['run_id']} / {stage}", details, flush=True)


def new_run(parent="/kaggle/working"):
    root = Path(parent) / ("catvton-checks-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    save(root / "scope.json", {"installs": False, "weights": False, "inference": False, "python": sys.version})
    event(root, "preparation", "queued", next_action="Run dependency audit; no installs.")
    return root


def dependency_report(distributions, roots, environment=None):
    """Selected distributions only; follow active extras and cycles."""
    from packaging.requirements import Requirement
    from packaging.markers import default_environment
    from packaging.utils import canonicalize_name as name
    env = environment or default_environment()
    pending = [(name(r), ()) for r in roots]
    visited, core, blockers = set(), set(), []
    while pending:
        owner, extras = pending.pop()
        if (owner, extras) in visited:
            continue
        visited.add((owner, extras))
        core.add(owner)
        dist = distributions.get(owner)
        if dist is None:
            blockers.append(f"Required distribution missing: {owner}")
            continue
        for raw in dist.requires or []:
            req = Requirement(raw)
            if req.marker and not any(req.marker.evaluate(dict(env, extra=e)) for e in ("", *extras)):
                continue
            target = name(req.name)
            installed = distributions.get(target)
            if installed is not None and req.specifier and not req.specifier.contains(installed.version, prereleases=True):
                blockers.append(f"{owner} requires {req}; selected {installed.version}")
            pending.append((target, tuple(sorted(req.extras))))
    outside = []
    for owner, dist in distributions.items():
        if owner in core:
            continue
        for raw in dist.requires or []:
            req = Requirement(raw)
            if req.marker and not req.marker.evaluate(dict(env, extra="")):
                continue
            selected = distributions.get(name(req.name))
            if selected is None or (req.specifier and not req.specifier.contains(selected.version, prereleases=True)):
                outside.append(f"{owner} requires {req}; selected {selected.version if selected else 'MISSING'}")
    return dict(blockers=sorted(set(blockers)), outside_declared_graph=sorted(set(outside)),
                resolved={n: distributions[n].version for n in sorted(core) if n in distributions})


def audit(root):
    """Read package metadata and pip check; never resolve/install packages."""
    root = Path(root)
    event(root, "01-dependencies", "started")
    try:
        from packaging.utils import canonicalize_name
        selected = {}
        for dist in metadata.distributions():
            name = canonicalize_name(dist.metadata["Name"])
            if name not in selected:
                selected[name] = metadata.distribution(name)
        roots = list(ROOTS) + (["peft"] if "peft" in selected else [])
        report = dependency_report(selected, roots)
        report["version_drift"] = [f"{name}: expected {expected}, found {selected[name].version if name in selected else 'MISSING'}"
                                   for name, expected in EXPECTED.items()
                                   if name not in selected or selected[name].version != expected]
        if sys.version_info[:3] != (3, 13, 15):
            report["version_drift"].append("Python differs from reported 3.13.15: " + sys.version)
        result = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, timeout=120)
        (root / "pip-check.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
        report["pip_check_returncode"] = result.returncode
        save(root / "inventory.json", {n: d.version for n, d in sorted(selected.items())})
        save(root / "dependency-audit.json", report)
        print(json.dumps(report, indent=2))
        if report["blockers"] or report["version_drift"]:
            raise RuntimeError("Core conflicts or environment drift. Stop; share dependency-audit.json. No packages changed.")
        if result.returncode not in (0, 1) or (result.returncode and not report["outside_declared_graph"]):
            raise RuntimeError("Unclassified pip check failure. Stop; review pip-check.txt.")
        event(root, "01-dependencies", "completed", next_action="Review outside-graph conflicts before probes.")
        return report
    except BaseException as exc:
        event(root, "01-dependencies", "failed", error=repr(exc), next_action="Export logs; do not reinstall or retry blindly.")
        raise


def check_source(repo):
    repo = Path(repo).resolve()
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"], text=True)
    if revision != CODE_SHA or dirty.strip():
        raise RuntimeError("Source is not the clean pinned CatVTON checkout. Stop; do not overwrite it.")
    return repo


def prepare_source(root):
    """Fetch pinned source only, no LFS assets, models or Python packages."""
    root = Path(root)
    repo = root / "CatVTON"
    event(root, "02-source", "started")
    try:
        if repo.exists():
            raise RuntimeError("Source directory already exists. Preserve it; inspect logs instead of retrying.")
        env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
        commands = [["git", "init", str(repo)],
                    ["git", "-C", str(repo), "remote", "add", "origin", "https://github.com/Zheng-Chong/CatVTON.git"],
                    ["git", "-C", str(repo), "fetch", "--depth", "1", "origin", CODE_SHA],
                    ["git", "-C", str(repo), "checkout", "--detach", "FETCH_HEAD"]]
        with (root / "source.log").open("w", encoding="utf-8") as log:
            for command in commands:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
        check_source(repo)
        event(root, "02-source", "completed", next_action="Run CPU import probe.")
        return repo
    except BaseException as exc:
        event(root, "02-source", "failed", error=repr(exc), next_action="Export source.log; no automatic retry.")
        raise


CPU_PROBE = r'''
import json, sys, inspect
sys.path.insert(0, sys.argv[1])
import numpy as np
import torch, torchvision
from PIL import Image
from accelerate import load_checkpoint_in_model
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from diffusers.utils.torch_utils import randn_tensor
from transformers import CLIPImageProcessor
from model.pipeline import CatVTONPipeline
from model.utils import init_adapter
a = np.arange(16, dtype=np.float32).reshape(4, 4)
assert np.array_equal(torch.from_numpy(a).numpy(), a)
assert np.asarray(Image.fromarray(np.zeros((8,8,3), dtype=np.uint8))).shape == (8,8,3)
boxes = torch.tensor([[0.,0.,2.,2.],[0.,0.,2.,2.]])
assert torchvision.ops.nms(boxes, torch.tensor([.9,.8]), .5).tolist() == [0]
assert 'eta' in inspect.signature(DDIMScheduler.step).parameters
assert 'generator' in inspect.signature(DDIMScheduler.step).parameters
print(json.dumps({'status':'passed','checks':['CatVTON imports','NumPy/Torch bridge','Pillow','CPU torchvision NMS','DDIM signature'], 'model_loaded':False}))
'''

FP16_PROBE = r'''
import json, time
import torch
assert torch.cuda.is_available(), 'CUDA unavailable'
assert 'T4' in torch.cuda.get_device_name(0), 'Expected T4; stop and review hardware'
assert torch.cuda.get_device_capability(0) == (7,5)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.reset_peak_memory_stats(0)
torch.cuda.synchronize()
started = time.perf_counter()
with torch.inference_mode():
    x = torch.ones((32,32), device='cuda:0', dtype=torch.float16)
    y = x @ x
    assert y.dtype == torch.float16 and torch.isfinite(y).all().item()
    assert torch.equal(y, torch.full_like(y,32)), 'FP16 result incorrect'
torch.cuda.synchronize()
free, total = torch.cuda.mem_get_info(0)
print(json.dumps({'status':'passed','gpu':torch.cuda.get_device_name(0),
 'capability':list(torch.cuda.get_device_capability(0)), 'torch':torch.__version__,
 'cuda':torch.version.cuda, 'architectures':torch.cuda.get_arch_list(),
 'seconds':time.perf_counter()-started,'free_gib':free/2**30,'total_gib':total/2**30,
 'peak_allocated_gib':torch.cuda.max_memory_allocated(0)/2**30,
 'peak_reserved_gib':torch.cuda.max_memory_reserved(0)/2**30,
 'model_loaded':False, 'note':'32x32 arithmetic only; not model fit or inference validation'}))
'''


def memory():
    result = {}
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                key, value, _ = line.split()
                result[key.rstrip(":") + "_gib"] = int(value) / 1024**2
    return result


def probe(root, repo, kind, reviewed_outside=False):
    """One bounded child process; failures block this run, never auto-retry."""
    root = Path(root)
    if kind not in ("cpu", "fp16"):
        raise ValueError("Choose cpu or fp16")
    if list(root.glob("*-failed.json")) or list(root.glob("*-started.json")):
        raise RuntimeError("Prior failed/interrupted probe. Stop and export; do not auto-retry.")
    report = json.loads((root / "dependency-audit.json").read_text())
    if report["blockers"] or report["version_drift"]:
        raise RuntimeError("Dependency audit did not pass")
    if report["pip_check_returncode"] not in (0, 1) or (report["pip_check_returncode"] and not report["outside_declared_graph"]):
        raise RuntimeError("Unclassified pip check failure")
    if report["outside_declared_graph"] and not reviewed_outside:
        raise RuntimeError("Review outside-graph warnings; do not blindly acknowledge them")
    check_source(repo)
    if kind == "fp16" and not (root / "cpu-passed.json").exists():
        raise RuntimeError("CPU imports must pass first")
    if (root / (kind + "-passed.json")).exists():
        raise RuntimeError("Already passed; do not rerun this stage")
    for name, expected in report["resolved"].items():
        if metadata.version(name) != expected:
            raise RuntimeError("Dependency changed after audit: " + name)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", USE_TF="0", USE_FLAX="0",
               PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="" if kind == "cpu" else "0")
    started_file = root / (kind + "-started.json")
    save(started_file, {"status":"started", "memory_before":memory()})
    event(root, kind, "started", next_action="Wait for bounded probe; no weights are loaded.")
    started = time.perf_counter()
    try:
        with (root / (kind + ".log")).open("w", encoding="utf-8") as log:
            child = subprocess.Popen([sys.executable, "-B", "-c", CPU_PROBE if kind == "cpu" else FP16_PROBE, str(repo)],
                                     env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    with (root / (kind + "-memory.jsonl")).open("a", encoding="utf-8") as samples:
                        samples.write(json.dumps(dict(seconds=time.perf_counter()-started, **memory())) + "\n")
                    if time.perf_counter()-started > 180:
                        raise TimeoutError("Probe exceeded 180 seconds")
                    time.sleep(1)
            finally:
                if child.poll() is None:
                    child.kill()  # Only this diagnostic child, never the notebook kernel.
                    child.wait()
        output = (root / (kind + ".log")).read_text(encoding="utf-8")
        print(output)
        if child.returncode != 0:
            raise RuntimeError(f"{kind} probe exited {child.returncode}; exact output is in {kind}.log")
        details = json.loads(output.strip().splitlines()[-1])
        if details.get("status") != "passed":
            raise RuntimeError("Probe did not report success")
        save(root / (kind + "-passed.json"), details)
        started_file.unlink()
        event(root, kind, "completed", next_action="Export diagnostics; model loading remains unverified.")
        return details
    except BaseException as exc:
        save(root / (kind + "-failed.json"), {"error":repr(exc), "seconds":time.perf_counter()-started, "memory_after":memory()})
        event(root, kind, "failed", error=repr(exc), next_action="Stop. Export logs; no reinstall/retry.")
        raise


def loading_plan(root, helper_path):
    """Record the next gate without constructing a model or touching weights."""
    import runpy
    root = Path(root)
    helper = runpy.run_path(str(helper_path))
    if helper["CODE_SHA"] != CODE_SHA:
        raise RuntimeError("Experiment helper source revision differs")
    plan = {"status":"prepared_not_executed", "code_sha":CODE_SHA,
            "model_revisions":helper["REVISIONS"], "configuration":helper["CONFIG"],
            "helper_sha256":hashlib.sha256(Path(helper_path).read_bytes()).hexdigest(),
            "order":["A", "B", "C"], "D":"on_hold", "approval_required":True,
            "checks_before_loading":["Successful fresh CPU and FP16 probes; unchanged resolved package versions",
                "Resolve ALL frozen snapshots locally; missing files must stop, never download implicitly",
                "Verify VAE snapshot contents/revision, not only a cache directory name or nullable config hash",
                "Upstream hardcodes VAE repository: prepare a reviewed local-only revision override before loading",
                "Record system RAM and free GPU0 VRAM; reject a second resident pipeline",
                "Offline load only, FP16, compile=False, use_tf32=False, mix attention; preserve safety setting",
                "Record load seconds, peak RAM/VRAM, actual checkpoint hashes and exception; no pipeline call"],
            "experiment_adapter_contract":{
                "namespace":["REPO", "CODE_SHA", "model_revisions", "attn_path", "base_path", "PINS", "pipeline"],
                "PINS":"Use reviewed Kaggle resolved versions, NOT old Colab pins; no audit bypass",
                "inputs":"Use unchanged helper.prepare with private source files and original ZIP; stop on hash mismatch",
                "outputs":"New /kaggle/working batch; export after each case; retain original archive",
                "runner":"Unchanged helper.run_case; no A/B/C execution in this preparation notebook"}}
    save(root / "model-loading-plan.json", plan)
    event(root, "model-loading", "blocked", next_action="Separate approval and revision-safe loader required; no weights accessed.")
    return plan


def export(root):
    import zipfile
    root = Path(root)
    target = root.parent / (root.name + "-" + uuid.uuid4().hex[:8] + ".zip")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(root.iterdir()):
            if file.is_file() and file.suffix in (".json", ".jsonl", ".txt", ".log"):
                archive.write(file, file.name)
    event(root, "export", "checkpointed", archive=str(target), next_action="Download ZIP from notebook output; VM files alone are not durable.")
    return target
