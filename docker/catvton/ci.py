"""Stdlib-only GitHub build guards; no model/weights/inference implementation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import traceback
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

GIB = 1024 ** 3
# Conservative admission policy, NOT empirically measured peak requirements.
# Previous 150-200 GB recommendation was provisioning headroom, not a minimum.
MIN_CPUS = 2
MIN_AVAILABLE_GIB = 12
MIN_DISK_GIB = 60
FILES = ("Dockerfile", "requirements.lock", "manifest.json", "verify_lock.py", "run_example.py")
IGNORE = ["**", *["!" + name for name in FILES]]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def capture(*args):
    return subprocess.check_output(args, text=True, timeout=60).strip()


def resources():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        mem[key] = int(value.strip().split()[0]) * 1024
    available = mem["MemAvailable"]
    limit_path = Path("/sys/fs/cgroup/memory.max")
    if limit_path.exists() and limit_path.read_text().strip() != "max":
        remaining = int(limit_path.read_text()) - int(limit_path.with_name("memory.current").read_text())
        available = min(available, max(0, remaining))
    docker_root = Path(capture("docker", "info", "--format", "{{.DockerRootDir}}"))
    paths = [docker_root, Path(os.environ["RUNNER_TEMP"])]
    # Newer Docker image stores may use a separate containerd filesystem.
    if Path("/var/lib/containerd").exists():
        paths.append(Path("/var/lib/containerd"))
    # Read Docker/containerd mount space via sudo: their directories can be root-only.
    disks = {}
    for p in paths:
        free = int(capture("sudo", "df", "--output=avail", "-B1", str(p)).splitlines()[-1])
        disks[str(p)] = round(free / GIB, 3)
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "architecture": platform.machine(),
        "cpus": len(os.sched_getaffinity(0)),
        "total_ram_gib": round(mem["MemTotal"] / GIB, 3),
        "available_ram_gib": round(available / GIB, 3),
        "free_disk_gib": disks,
        "load_average": list(os.getloadavg()),
    }


def blockers(data):
    reasons = []
    if data["architecture"] not in ("x86_64", "amd64"):
        reasons.append(f'Architecture {data["architecture"]}; require linux/amd64')
    if data["cpus"] < MIN_CPUS:
        reasons.append(f'CPU count {data["cpus"]} < {MIN_CPUS}')
    if data["available_ram_gib"] < MIN_AVAILABLE_GIB:
        reasons.append(f'Available RAM {data["available_ram_gib"]} GiB < policy {MIN_AVAILABLE_GIB} GiB')
    for path, free in data["free_disk_gib"].items():
        if free < MIN_DISK_GIB:
            reasons.append(f'Free disk at {path}: {free} GiB < policy {MIN_DISK_GIB} GiB')
    return reasons


def stage_context(source, target):
    """Copy only reviewed build inputs; no symlinks, extra files, or parent context."""
    if target.exists():
        raise RuntimeError(f"Refusing to reuse context: {target}")
    names = (*FILES, ".dockerignore")
    for name in names:
        p = source / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 1024 * 1024:
            raise RuntimeError(f"Invalid/non-regular/oversized context input: {name}")
    rules = [s.strip() for s in (source / ".dockerignore").read_text().splitlines() if s.strip()]
    if rules != IGNORE:
        raise RuntimeError("Docker context allowlist changed; review before building")
    target.mkdir(parents=True)
    hashes = {}
    for name in names:
        data = (source / name).read_bytes()
        (target / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def image_names(repo, sha, run, attempt):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Unexpected repository identifier")
    if not re.fullmatch(r"[a-f0-9]{40}", sha) or not run.isdigit() or not attempt.isdigit():
        raise ValueError("Unexpected commit/run identity")
    owner, name = repo.lower().split("/")
    package = name + "-catvton"
    base = f"ghcr.io/{owner}/{package}"
    return package, base, f"{base}:sha-{sha}-run-{run}-{attempt}"


def append_env(key, value):
    if "\n" in value or "\r" in value:
        raise ValueError("Multiline environment value refused")
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as f:
        f.write(f"{key}={value}\n")


def preflight(report):
    print(f'[started] Run {os.environ["GITHUB_RUN_ID"]}: preflight', flush=True)
    data = resources()
    data["docker_version"] = capture("docker", "version")
    data["repository"] = os.environ["GITHUB_REPOSITORY"]
    data["commit"] = os.environ["GITHUB_SHA"]
    data["runner_image"] = {k: os.environ.get(k) for k in ("ImageOS", "ImageVersion")}
    data["policy"] = dict(min_cpus=MIN_CPUS, min_available_ram_gib=MIN_AVAILABLE_GIB,
                          min_free_disk_gib=MIN_DISK_GIB, measured_build_peaks=False)
    data["blockers"] = blockers(data)
    write_json(report / "preflight.json", data)
    print(json.dumps(data, indent=2), flush=True)
    if data["blockers"]:
        raise RuntimeError("[blocked] " + "; ".join(data["blockers"]) +
                           ". No image pulled/built. Stop; no automatic retry or paid fallback.")
    hashes = stage_context(Path(__file__).resolve().parent, Path(os.environ["CONTEXT_DIR"]))
    write_json(report / "context-sha256.json", hashes)
    package, base, image = image_names(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_SHA"],
                                     os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"])
    for k, v in (("CATVTON_PACKAGE", package), ("CATVTON_BASE", base), ("CATVTON_IMAGE", image)):
        append_env(k, v)
    print("[completed] Preflight only; passing admission does not prove build feasibility.", flush=True)


def package_metadata(endpoint):
    request = Request("https://api.github.com" + endpoint, headers={
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "catvton-build-privacy-check",
    })
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return None
        raise RuntimeError(f"Package visibility lookup failed: HTTP {error.code}; stop") from None


def require_private(metadata, must_exist=False):
    if metadata is None:
        if must_exist:
            raise RuntimeError("Published package metadata unavailable; cannot verify private visibility")
        return "Not found/accessible; new GHCR packages default to private. Push may fail if inaccessible."
    if metadata.get("visibility") != "private":
        raise RuntimeError(f'Package visibility is {metadata.get("visibility")!r}; refusing publication')
    return "Existing package is private"


def privacy(report, must_exist):
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    owner = event["repository"]["owner"]
    kind = {"Organization": "orgs", "User": "users"}[owner["type"]]
    endpoint = f'/{kind}/{quote(owner["login"], safe="")}/packages/container/{quote(os.environ["CATVTON_PACKAGE"], safe="")}'
    result = require_private(package_metadata(endpoint), must_exist)
    write_json(report / ("privacy-after.json" if must_exist else "privacy-before.json"),
               dict(package=os.environ["CATVTON_PACKAGE"], assessment=result))
    print(result, flush=True)


def select_digest(digests, base):
    matches = [d for d in digests if re.fullmatch(re.escape(base) + r"@sha256:[a-f0-9]{64}", d)]
    if len(matches) != 1:
        raise RuntimeError("Missing/ambiguous published digest; no deployment reference recorded")
    return matches[0]


def digest(report):
    values = json.loads(capture("docker", "image", "inspect", os.environ["CATVTON_IMAGE"],
                                "--format", "{{json .RepoDigests}}"))
    value = select_digest(values or [], os.environ["CATVTON_BASE"])
    # GITHUB_ENV becomes visible only in the NEXT workflow step.
    append_env("CATVTON_DIGEST", value)
    (report / "published-image.txt").write_text(value + "\n", encoding="utf-8")
    print(value, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "privacy", "digest", "monitor"))
    parser.add_argument("--must-exist", action="store_true")
    args = parser.parse_args()
    report = Path(os.environ["REPORT_DIR"])
    report.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "preflight":
            preflight(report)
        elif args.mode == "privacy":
            privacy(report, args.must_exist)
        elif args.mode == "digest":
            digest(report)
        else:
            while True:
                sample = json.dumps(resources())
                with (report / "resources.jsonl").open("a", encoding="utf-8") as f:
                    f.write(sample + "\n")
                print("[progress] " + sample, flush=True)
                time.sleep(60)
    except Exception:
        (report / f"{args.mode}-traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
