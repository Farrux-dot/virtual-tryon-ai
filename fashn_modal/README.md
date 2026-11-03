# FASHN Modal Studio v3 Canary

This package is the maintainable extraction of the working FASHN VTON Modal
backend and authenticated Gradio Testing Studio. It supports approved model
evaluation only. Importing these modules does not deploy an application, build
an image, make a remote call, or allocate a GPU.

## Isolation from Studio v2

Studio v3 is configured as a separate canary and must not be deployed over the
working Studio v2 applications.

| Resource | Studio v2 protected name | Studio v3 canary name |
|---|---|---|
| Backend application | `fashn-vton-backend` | `fashn-vton-backend-v3-canary` |
| Recovery application | None | `fashn-result-recovery-v3-canary` |
| Studio application | `fashn-testing-studio` | `fashn-testing-studio-v3-canary` |
| GPU function | `generate_tryon` | `generate_tryon` |
| Volume | `fashn-vton-storage` | `fashn-vton-storage` |
| Secret | `fashn-testing-auth` | `fashn-testing-auth` |

The shared Volume and Secret are intentionally preserved. Canary test records
use `/mnt/fashn/studio_tests_v3_canary/<test-id>/`, while Studio v2 retains its
existing `/mnt/fashn/studio_tests/<test-id>/` records. The Studio v3 temporary
download cache also uses its own `fashn-studio-v3-canary-downloads` directory.

The Studio and backend share one validated dictionary response contract. A
legacy Studio v2 tuple response, missing field, unexpected field, empty binary
artifact, or mismatched test ID stops the request with a version-mismatch error.

## Extraction record

The untouched local backup is
`notebooks/fashn_modal_development_backup.ipynb.ipynb`.

- The final GPU environment comes from notebook cells 56 and 81.
- The deployed backend implementation comes from cell 83.
- The final deployed, queue-disabled Studio comes from cell 89.
- Successful notebook evidence includes the 30-step and 50-step official tests,
  backend deployment, backend lookup, Studio v2 deployment, and replacement
  Studio deployment.
- Failed or obsolete cells were not copied: cell 40 used a missing local
  downloader, cell 75 requested unsupported notebook stdin, cell 80 depended on
  lost notebook globals, and cell 88 called a removed Modal API.

The notebook is ignored by Git because its outputs contain deployment URLs,
transient token identifiers, and embedded images. Ignoring it does not delete
or alter the local backup.

## Runtime and dependency provenance

The image preserves the notebook's Python 3.12, PyTorch 2.8.0,
TorchVision 0.23.0, CUDA 12.8 wheel channel, Transformers 4.56.0,
FASHN Human Parser 0.1.1, ONNX 1.19.1, OpenCV 5.0.0.93, NumPy 2.1.2,
Hugging Face Hub 0.34.4, and two-stage ONNX Runtime installation. Dependencies
are first resolved with ONNX Runtime GPU 1.31.0, then the runtime wheel is
replaced with 1.26.0 using `--no-deps`.

Previously unconstrained direct packages reuse exact versions from the
repository's prepared FASHN RunPod runtime where they remain compatible with
the successful Modal environment. NumPy and Hugging Face Hub are deliberate
exceptions. The working notebook recorded NumPy 2.1.2, and OpenCV 5.0.0.93
requires NumPy 2 or newer on Python 3.12. It also recorded Hugging Face Hub
0.34.4, which satisfies Transformers 4.56.0's `>=0.34.0,<1.0` requirement.
Copying the RunPod NumPy 1.26.4 and Hugging Face Hub 0.26.2 pins into the Modal
image made the prepared dependency set inconsistent with the validated Modal
environment.

| Package | Pinned version | Evidence status |
|---|---:|---|
| Safetensors | 0.4.5 | Recorded in `runpod/fashn_vton/requirements.runtime.txt` |
| Hugging Face Hub | 0.34.4 | Recorded in the successful Modal notebook environment; required by Transformers 4.56.0 |
| Pillow | 11.0.0 | Recorded in the RunPod runtime lock |
| NumPy | 2.1.2 | Recorded in the successful Modal notebook environment; required by OpenCV 5.0.0.93 |
| Matplotlib | 3.9.2 | Recorded in the RunPod runtime lock |
| tqdm | 4.66.6 | Recorded in the RunPod runtime lock |

The corrected direct dependency constraints pass the Python 3.12 metadata
checks and CPU-only regression tests. A real pip dry-run accepted the corrected
constraints and began downloading selected Linux wheels, but the local network
timed out before pip could return a final success code. The set has not yet
completed a fresh Modal image build, and Modal's resolved transitive dependency
set remains unpinned. The first approved canary build must run `pip check`,
record `pip freeze --all`, and stop on any resolver, native-library, or import
error. Do not adjust versions during that paid build without review.

## Modules

- `config.py` contains canary names, the source revision, dependency versions,
  limits, and persistent paths.
- `requirements-deploy.txt` pins the minimal Modal client for the isolated
  Windows deployment environment.
- `core.py` contains validation, the shared backend response contract, run
  identifiers, status events, and error redaction.
- `artifacts.py` creates side-by-side comparisons, downloadable ZIP bundles,
  and durable test history.
- `backend.py` defines one L4 GPU inference function plus two CPU-only history
  and bundle functions.
- `recovery.py` validates legacy 32-character hexadecimal IDs and reads only the
  fixed `result.png` and `metadata.json` files from an allowed record directory.
- `recovery_backend.py` defines a separate CPU-only recovery application. It has
  no GPU request, model imports, or generation function.
- `studio_v3.py` defines the authenticated Studio v3 interface. Generation uses
  `fashn-vton-backend-v3-canary`; recovery uses only
  `fashn-result-recovery-v3-canary`.

Each completed test stores the normalized person and garment images, generated
result, comparison, metadata, and downloadable ZIP in the canary namespace.
Failed runs retain metadata and a redacted error log. Missing weights or parser
cache produce a `blocked` record with a clear next action. The Studio does not
retry failed GPU runs automatically.

## Automatic image preprocessing

Studio v3 accepts still JPEG, PNG, and WebP uploads. Its CPU container validates
the file contents rather than trusting the filename, rejects corrupt or animated
images, applies EXIF orientation, and checks the pixel and upload safety limits
before calling the GPU function. An invalid image therefore stops in the Studio
without a `generate_tryon` remote call.

Images already within the 10 MB backend payload limit and the 8,192-pixel side
limit pass through unchanged when no EXIF correction is required. Other images
are processed in this order:

1. Apply the orientation stored in EXIF metadata.
2. Reduce a side longer than 8,192 pixels with Lanczos resampling. Images are
   never enlarged.
3. Try an optimized lossless encoding for PNG or WebP.
4. For photographic images that still exceed 10 MB, use high-quality JPEG or
   WebP compression and reduce dimensions only as needed. The minimum configured
   quality is 80.

The Studio allows an original upload of at most 50 MB and 40 million pixels.
It stores the exact original bytes and the inference-ready bytes under separate
filenames in the canary test directory before making the remote GPU call. The
record includes original and inference dimensions, detected formats, byte sizes,
SHA256 checksums, EXIF handling, resize scale, encoding method, lossless status,
and quality. The result ZIP retains the legacy `person.png` and `garment.png`
files and also includes the separate original and inference-ready files. The
backend still accepts the same positional byte arguments and returns the same
five-field dictionary.

The Gradio image components use filepath uploads with `image_mode=None`. Gradio
therefore passes a temporary file for a valid uploaded format without forcing an
RGB conversion before our validator reads it. Original photographs remain in
the private Modal Volume and must not be copied into Git. The pinned Gradio
component behavior still requires a canary runtime check before any v2 rollout.

## Result recovery

The canary Studio has a `Recover Result` control for durable Studio v2 records
under `/mnt/fashn/studio_tests/<test-id>/`. Recovery accepts only the exact
lowercase 32-character hexadecimal IDs emitted by Studio v2. It resolves that
one directory beneath the fixed legacy root and reads only `result.png` and
`metadata.json`. Symlinked paths, traversal text, arbitrary filenames, empty
files, oversized files, and non-PNG result payloads are rejected.

The returned metadata is limited to test ID, category, diffusion steps, and
execution time. A missing or malformed metadata file produces a warning but
does not hide an otherwise valid result image. A missing record or result image
stops with a friendly message. Recovery writes no persistent files and never
calls `generate_tryon`. The original PNG bytes are atomically copied, without
recompression, into a controlled directory owned by the authenticated canary
Studio container. Gradio's cache is explicitly placed under that same
directory, and the mount allows only that directory for local file serving.

Authentication remains on the whole Gradio application through the existing
`fashn-testing-auth` Secret. The Studio web container stays available for ten
minutes after activity so its process-local Gradio login token and download
cache remain valid long enough for the browser request. A link is still
intentionally ephemeral: after a Studio container restart, sign in and click
`Recover Result` again. This recreates an identical local copy from the durable
source in `fashn-vton-storage` without running inference. The recovery service
continues to read the shared Volume without modifying it.

Recovery requires a known test ID. It does not list legacy records, report a
job's live state, recover a result that was never committed to the Volume, or
prove that a GPU process completed normally. A future reviewed change should
add a durable job ledger with queued, started, checkpointed, completed, failed,
and recovered states plus authenticated history lookup. That mechanism is not
part of this patch.

## Local validation

Run these checks from the repository root. They do not contact Modal or use a
GPU:

```powershell
python3.12 -m compileall -q fashn_modal tests
python3.12 -m unittest tests.test_fashn_result_recovery tests.test_fashn_image_preprocessing tests.test_fashn_modal_migration -v
git diff --check
```

## Safest Studio v2 rollout

Do not deploy these files over the working v2 applications. First deploy and
validate the isolated v3 canary described below. Validation should cover JPEG,
PNG, WebP, EXIF rotation, an input larger than 10 MB, bundle contents, canary
history, and one separately approved GPU smoke test.

After that evidence is reviewed, prepare a separate v2 release that imports the
same `preprocessing.py` helper and stages originals in the existing v2 namespace.
Keep the current `generate_tryon` arguments and response unchanged. Record the
current v2 deployment version before deploying, use Modal's rolling strategy,
and keep the recorded version available for rollback. This task does not modify
or deploy Studio v2.

## Studio v2 authentication reliability patch

`studio_v2_auth_patch.py` is an isolated, undeployed replacement definition for
the existing `fashn-testing-studio` web function. It preserves Gradio 5.50.0,
the existing Secret, the six generation inputs, the tuple backend response, and
the `fashn-vton-backend/generate_tryon` lookup. The cost-efficient runtime
policy uses `min_containers=0`, `max_containers=1`, and a 1,200-second
scaledown window. The Studio can therefore shut down after twenty minutes of
inactivity instead of keeping a CPU container warm indefinitely.

The patch does not make Gradio sessions persistent. A crash, platform
replacement, redeployment, or expected idle shutdown still creates a new
Gradio cookie identifier and an empty token map. After such an event, refresh
the browser and sign in again. The login page and Studio both explain that
action. A stale login is rejected before the generation callback can invoke the
GPU backend. A stateless signed session or external identity provider would
survive replacements, but that is a larger authentication redesign and is not
included.

The selected policy avoids continuous idle CPU usage but accepts a cold start
and fresh login after shutdown. Do not deploy the patch until the current
Studio v2 rollback version has been recorded. Local imports and tests do not
deploy the application or call the GPU backend.

## Studio v2 asynchronous generation patch (local preparation only)

`async_jobs.py`, `backend_v2_async_patch.py`, and
`studio_v2_async_patch.py` prepare a reviewed replacement for the synchronous
Studio v2 request path. They have not been deployed. The Studio validates and
preprocesses both uploads, reserves a 32-character job ID, writes the original
and inference-ready inputs under the separate `studio_jobs_v2_async`
namespace, commits that record, and only then calls Modal `spawn` once. The
browser receives the job ID without waiting for L4 scheduling.

The stable duplicate key hashes the exact original and inference-ready input
digests, all generation settings, and the async contract version. Repeating the
same request returns the existing job; it never creates a second GPU call
automatically. Status refresh first checks `studio_tests/<job_id>` on the
persistent Volume, then performs a non-blocking Function Call result check.
Only a persistent backend checkpoint can prove `Running`. An unfinished Modal
call remains `Pending`. Unknown or expired call IDs are marked stale without
guessing a terminal state or resubmitting.

The backend keeps the original six arguments and tuple response. Its only
contract addition is an optional seventh `test_id`, required so the CPU Studio
knows the future result path before an L4 begins. The L4, model revision,
weights location, categories, photo types, diffusion settings, and official
pipeline invocation are unchanged. The backend writes `running`, `completed`,
or `failed` metadata into the existing `studio_tests` namespace and commits
the result before returning.

Cancellation targets only the saved Function Call ID with
`cancel(terminate_containers=False)`. A successful cancellation request does
not immediately change the job to `Cancelled`; a later refresh must observe
Modal's cancellation result. `NotFoundError`, expired output, and cancellation
errors remain visible reconciliation conditions and never clear the queue.
Completed images are recovered from the existing Volume and copied byte for
byte into the authenticated Studio container's allowed download directory.

Run the local checks without contacting Modal:

```powershell
python3.12 -m compileall -q fashn_modal tests\test_fashn_async_workflow.py
python3.12 -m unittest tests.test_fashn_async_workflow -v
python3.12 -m unittest discover -s tests -p "test_fashn_*.py" -v
git diff --check
```

### Future controlled deployment and rollback

Deployment is not authorized by this preparation. Before a later deployment,
verify the workspace, reconcile every Pending or Running call, record both
current versions, and confirm the exact names below. Deploy the backend first
because the asynchronous Studio sends the optional job ID; deploy the Studio
only after the backend definition is verified.

```powershell
$env:PYTHONUTF8 = "1"
$modal = ".\.venv-modal\Scripts\python.exe"

& $modal -m modal token info
& $modal -m modal app info fashn-vton-backend
& $modal -m modal app info fashn-testing-studio
& $modal -m modal app history fashn-vton-backend --json
& $modal -m modal app history fashn-testing-studio --json

& $modal -m modal deploy -m fashn_modal.backend_v2_async_patch --strategy rolling
& $modal -m modal app info fashn-vton-backend

& $modal -m modal deploy -m fashn_modal.studio_v2_async_patch --strategy rolling
& $modal -m modal app info fashn-testing-studio
```

For rollback, use the exact versions recorded before deployment. Roll back the
Studio first so it stops sending the optional job ID, then roll back the
backend. Do not stop either application and do not modify the shared Volume.

```powershell
& $modal -m modal app rollback fashn-testing-studio <RECORDED_STUDIO_VERSION> --strategy rolling
& $modal -m modal app rollback fashn-vton-backend <RECORDED_BACKEND_VERSION> --strategy rolling
```

The first approved end-to-end validation should use one consented, non-private
sample and the lowest normal setting of 10 steps. Confirm that Submit returns a
job ID promptly, repeated Submit reuses it, Pending survives a Studio restart,
Running appears only after the backend checkpoint, recovery downloads the same
PNG SHA256, and cancellation is not used unless separately approved. Restore
the backend autoscaler to its recorded cost-control settings after validation.

## Generation performance monitoring local preparation

The active asynchronous deployment was verified read-only on 1 November 2026:
Studio `fashn-testing-studio` is v6 and backend `fashn-vton-backend` is v2. The
completed job `d9d8da43f87e4ff1a841ac4a8cbe6668` provides these persisted
measurements:

- Studio submission to backend start checkpoint: 1,004.764 seconds.
- Backend start checkpoint to completion: 34.804 seconds.
- Studio submission to completion: 1,039.567 seconds.
- Official pipeline construction and inference timer: 21.72 seconds.

Modal's call history independently reports enqueue and start timestamps plus a
35.758-second function execution duration. Its `startup_time_seconds` field is
null, so the job does not support a separate container-startup measurement.
The existing record also has no recovery timestamp. Neither value is inferred.

`performance.py` calculates verified timing fields and delay warnings without a
Modal import. The default warning thresholds are 2, 5, and 15 minutes. A future
Studio deployment can override all three with the comma-separated
`FASHN_DELAY_WARNING_MINUTES` environment value. Pending jobs use submission to
the observation time only for a clearly labelled current-wait warning. Running
and completed jobs use persisted scheduling and execution evidence.

Performance events use the separate
`/mnt/fashn/studio_performance_v1/events/<job-id>/` namespace. Each file is
created once with exclusive file creation. Repeated refreshes of the same state
and warning level therefore do not add duplicates or overwrite evidence. The
existing `studio_jobs_v2_async` and `studio_tests` records remain unchanged.
The Studio measures a future recovery operation with a local monotonic timer;
the current completed job continues to show recovery timing as unavailable.

The Studio adds two read-only panels. Verified performance shows scheduling,
execution, total, pipeline, startup, and recovery durations. Execution options
only recommends when to review a separately approved L4 warm-container test or
24 GB baseline. It never switches GPUs, submits, retries, cancels, or clears a
queue.

Run the local checks before any future deployment:

```powershell
.\.venv-modal\Scripts\python.exe -m compileall -q fashn_modal tests
.\.venv-modal\Scripts\python.exe -m unittest discover -s tests -p "test_fashn_*.py" -v
git diff --check
```

A later approved rollout changes only the CPU Studio definition. Record the
then-current version, confirm no Pending or Running GPU inputs, and deploy
`fashn_modal.studio_v2_async_patch` once with the rolling strategy. Do not
deploy the backend for this monitoring change.

```powershell
$env:PYTHONUTF8 = "1"
$modal = ".\.venv-modal\Scripts\python.exe"

& $modal -m modal app history fashn-testing-studio --json
& $modal -m modal app history fashn-vton-backend --json
& $modal -m modal function calls fashn-vton-backend/generate_tryon --tail 20 --show-function-call-id --json
& $modal -m modal container list --json
& $modal -m modal deploy -m fashn_modal.studio_v2_async_patch --strategy rolling
& $modal -m modal app info fashn-testing-studio
```

If CPU-only validation fails, roll back only the Studio to the exact version
recorded before deployment. The monitoring rollout subsequently advanced the
Studio to v7, so every future rollout must recheck the live version rather than
reuse the historical v6 value below.

```powershell
& $modal -m modal app rollback fashn-testing-studio <RECORDED_STUDIO_VERSION> --strategy rolling
```

## GPU session manager local preparation

The local Studio patch contains an authenticated GPU session panel with Start
GPU, Refresh GPU Status, and Stop GPU controls. This preparation has not been
deployed. The last verified cloud baseline is Studio v7 and backend v2.

The controls use only Modal's documented `Function.info()`,
`Function.autoscaler.settings()`, `Function.autoscaler.update()`, and
`Function.get_current_stats()` methods. Modal credentials remain in the Studio
CPU container. The browser receives only normalized state and cost estimates.
The session code never calls `generate_tryon`, cancels a Function Call, clears a
queue, or stops a container directly.

Start GPU first checks that the deployed backend requests exactly one NVIDIA
L4 and that neither Modal's backlog/running counts nor persisted asynchronous
records show Pending or Running work. It records the exact current autoscaler
settings, requests `min_containers=1` and `max_containers=1`, and waits in a
detached CPU-only Modal Function for at most 300 seconds. Ready is recorded only
after `get_current_stats()` reports one live runner. The worker then releases
the floor to zero and sets `scaledown_window=300`. It does not submit inference.
If readiness fails, it makes one restoration attempt and records whether any
billing risk remains.

Modal's own autoscaler supplies browser-independent idle shutdown. Once the
floor is zero, webpage refreshes do not touch the backend and therefore do not
reset GPU idleness. Actual Pending or Running inputs keep the backend active;
after work finishes, Modal may retain the idle L4 for up to five minutes. Modal
documents that substantially overprovisioned containers can stop sooner. A
later status refresh reconciles persistent state with live runner counts.

Stop GPU blocks before any update when either the Modal backlog/running counts
or a persisted Job ID is active. Otherwise it restores the exact settings saved
by Start and observes live runners for up to 300 seconds. Off is displayed only
after the live-runner count reaches zero. Missing baseline settings, stale
status, failed restoration, and failed shutdown all produce Unknown or Error
with a billing warning instead of guessing.

State survives Studio restarts in the separate
`/mnt/fashn/studio_gpu_sessions_v1/` namespace. It contains operation IDs,
settings, timestamps, normalized counters, and audit events. It contains no
credentials, photographs, or model data. Duplicate Start or Stop clicks reuse
or reject the active operation rather than changing the autoscaler twice.

The displayed cost is an estimate, not a Modal invoice. At public list rates
checked on 1 November 2026, one L4, two physical CPU cores, and 8 GiB RAM total
about USD 0.9575 per warm hour, or about USD 0.0798 for five minutes. Startup
time before Ready and platform rounding are not independently measured. The
detached 0.125-core, 256 MiB control worker costs well under one cent for a
five-minute timeout at the same list rates.

Each Start creates a new session identifier and clears prior readiness,
shutdown, failure, and cost state. The panel separately shows startup wait,
verified readiness, observed running duration, and an estimate derived only
from that session's valid Ready-to-observation interval. A failed, timed-out,
incomplete, invalid, or legacy session record shows its cost as unavailable;
it cannot inherit a previous session's timing or estimate. Immutable event
records retain prior sessions for diagnostics.

Run local validation only until deployment receives separate approval:

```powershell
.\.venv-modal\Scripts\python.exe -m compileall -q fashn_modal tests
.\.venv-modal\Scripts\python.exe -m unittest discover -s tests -p "test_fashn_*.py" -v
git diff --check
```

For a future controlled rollout, first verify workspace, versions, calls,
containers, and autoscaler settings without changing them. Record Studio v7 as
the expected rollback point only after verifying it again. Deploy the Studio
module once; do not deploy the backend.

```powershell
$env:PYTHONUTF8 = "1"
$modal = ".\.venv-modal\Scripts\python.exe"

& $modal -m modal token info
& $modal -m modal app history fashn-testing-studio --json
& $modal -m modal app history fashn-vton-backend --json
& $modal -m modal function calls fashn-vton-backend/generate_tryon --tail 20 --show-function-call-id --json
& $modal -m modal function autoscaler settings fashn-vton-backend/generate_tryon
& $modal -m modal container list --json
& $modal -m modal deploy -m fashn_modal.studio_v2_async_patch --strategy rolling
```

The first cloud test must not upload images or click Submit. Sign in, click
Refresh GPU Status, then Start GPU once. Verify Starting, Ready, one live L4,
minimum zero after readiness, and automatic shutdown within the documented idle
window. Click Stop GPU if the container remains live, then verify Off, restored
autoscaler settings, no generation calls, and no saved-result changes.

If any control, login, startup, or restoration check fails, roll back only the
Studio to the version recorded immediately before deployment:

```powershell
& $modal -m modal app rollback fashn-testing-studio <RECORDED_STUDIO_VERSION> --strategy rolling
```

After rollback, verify the Studio version, backend v2, empty active call list,
no live L4 container, original autoscaler settings, and unchanged Volume data.

## Isolated Windows Modal CLI

Python 3.12 is required. The environment contains the Modal client and its CLI
dependencies only; GPU libraries and model weights belong in Modal, not on the
Windows computer.

```powershell
python3.12 -m venv .venv-modal
.\.venv-modal\Scripts\python.exe -m pip install --requirement fashn_modal\requirements-deploy.txt
.\.venv-modal\Scripts\python.exe -m pip check
.\.venv-modal\Scripts\python.exe -m modal --version
```

Authentication and all commands below contact Modal. Do not run them until the
corresponding cloud action is approved.

```powershell
.\.venv-modal\Scripts\python.exe -m modal setup
.\.venv-modal\Scripts\python.exe -m modal token info
```

## Canary deployment requiring approval

### Read-only resource confirmation

Before deployment, record the current v2 and canary state:

```powershell
$modal = ".\.venv-modal\Scripts\python.exe"
& $modal -m modal app info fashn-vton-backend
& $modal -m modal app info fashn-testing-studio
& $modal -m modal app list
& $modal -m modal volume list
& $modal -m modal secret list
```

Confirm that the existing v2 applications remain deployed, the
`fashn-vton-storage` Volume exists, and the `fashn-testing-auth` Secret exists.
Do not invoke `generate_tryon` during this check.

### Deploy the isolated canary

Run only after explicit deployment approval:

Both deployment modules export their canary `Modal.App` object through the
module-level `app` attribute required by `modal deploy -m`.

```powershell
$modal = ".\.venv-modal\Scripts\python.exe"

& $modal -m modal deploy -m fashn_modal.recovery_backend --strategy rolling
& $modal -m modal app info fashn-result-recovery-v3-canary

& $modal -m modal deploy -m fashn_modal.studio_v3 --strategy rolling
& $modal -m modal app info fashn-testing-studio-v3-canary
```

For the CPU-only recovery canary, stop here. Open the canary Studio URL, sign in
with the existing authentication credentials, recover a known Studio v2 test
ID, and download the result within ten minutes. Confirm the browser download
finishes, then compare its SHA256 with the digest shown in the Studio status.
Wait more than ten minutes or allow the container to restart, sign in again,
click `Recover Result`, and confirm a fresh link works with the same SHA256.
Do not click `Generate Try-On` during this validation. These two deployments do
not build or invoke the GPU backend.

The following separate step belongs to the broader Studio v3 generation canary
and still requires explicit GPU deployment approval:

```powershell
& $modal -m modal deploy -m fashn_modal.backend --strategy rolling
& $modal -m modal app info fashn-vton-backend-v3-canary
```

Verify that the backend exposes `generate_tryon`, `list_test_history`, and
`get_test_bundle`. Open only the canary Studio URL and verify authentication,
friendly input validation, empty or canary-only history, and bundle handling.
Do not generate an image until GPU execution receives separate approval.

### Canary rollback and removal

Record deployment history before changing a canary:

```powershell
& $modal -m modal app history fashn-vton-backend-v3-canary
& $modal -m modal app history fashn-result-recovery-v3-canary
& $modal -m modal app history fashn-testing-studio-v3-canary
```

If the Modal workspace supports rollback and the canary has a known-good prior
version, roll back only the canary application to the recorded version. If this
is its first version or rollback is unavailable, leave Studio v2 untouched and
stop only the canary applications after preserving logs:

```powershell
& $modal -m modal app logs fashn-vton-backend-v3-canary --tail 1000 --timestamps
& $modal -m modal app logs fashn-result-recovery-v3-canary --tail 1000 --timestamps
& $modal -m modal app logs fashn-testing-studio-v3-canary --tail 1000 --timestamps
& $modal -m modal app stop fashn-testing-studio-v3-canary
& $modal -m modal app stop fashn-result-recovery-v3-canary
& $modal -m modal app stop fashn-vton-backend-v3-canary
```

`modal app stop` is destructive for that canary deployment and therefore needs
separate approval. It does not target either Studio v2 application, the shared
Volume, or the shared Secret. Redeploy the canary modules after a correction;
do not rename or stop the v2 applications as part of v3 rollback.
