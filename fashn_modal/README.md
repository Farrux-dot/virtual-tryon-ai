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
FASHN Human Parser 0.1.1, ONNX 1.19.1, OpenCV 5.0.0.93, and two-stage ONNX
Runtime installation. Dependencies are first resolved with ONNX Runtime GPU
1.31.0, then the runtime wheel is replaced with 1.26.0 using `--no-deps`.

Previously unconstrained direct packages now reuse exact versions from the
repository's prepared FASHN RunPod runtime:

| Package | Pinned version | Evidence status |
|---|---:|---|
| Safetensors | 0.4.5 | Recorded in `runpod/fashn_vton/requirements.runtime.txt` |
| Hugging Face Hub | 0.26.2 | Recorded in the RunPod runtime lock |
| Pillow | 11.0.0 | Recorded in the RunPod runtime lock |
| NumPy | 1.26.4 | Recorded in the RunPod runtime lock |
| Matplotlib | 3.9.2 | Recorded in the RunPod runtime lock |
| tqdm | 4.66.6 | Recorded in the RunPod runtime lock |

These versions are verified repository selections, not a claim that this exact
combination has already completed a fresh Modal image build with PyTorch 2.8.0.
Modal's resolved transitive dependency set also remains unpinned. The first
approved canary build must run `pip check`, record `pip freeze --all`, and stop
on any resolver, native-library, or import error. Do not adjust versions during
that paid build without review.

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
- `studio_v3.py` defines the authenticated Studio v3 interface and looks up only
  `fashn-vton-backend-v3-canary`.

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

## Local validation

Run these checks from the repository root. They do not contact Modal or use a
GPU:

```powershell
python3.12 -m compileall -q fashn_modal tests/test_fashn_modal_migration.py
python3.12 -m unittest tests.test_fashn_image_preprocessing tests.test_fashn_modal_migration -v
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

```powershell
$modal = ".\.venv-modal\Scripts\python.exe"

& $modal -m modal deploy -m fashn_modal.backend --strategy rolling
& $modal -m modal app info fashn-vton-backend-v3-canary

& $modal -m modal deploy -m fashn_modal.studio_v3 --strategy rolling
& $modal -m modal app info fashn-testing-studio-v3-canary
```

Verify that the backend exposes `generate_tryon`, `list_test_history`, and
`get_test_bundle`. Open only the canary Studio URL and verify authentication,
friendly input validation, empty or canary-only history, and bundle handling.
Do not generate an image until GPU execution receives separate approval.

### Canary rollback and removal

Record deployment history before changing a canary:

```powershell
& $modal -m modal app history fashn-vton-backend-v3-canary
& $modal -m modal app history fashn-testing-studio-v3-canary
```

If the Modal workspace supports rollback and the canary has a known-good prior
version, roll back only the canary application to the recorded version. If this
is its first version or rollback is unavailable, leave Studio v2 untouched and
stop only the canary applications after preserving logs:

```powershell
& $modal -m modal app logs fashn-vton-backend-v3-canary --tail 1000 --timestamps
& $modal -m modal app logs fashn-testing-studio-v3-canary --tail 1000 --timestamps
& $modal -m modal app stop fashn-testing-studio-v3-canary
& $modal -m modal app stop fashn-vton-backend-v3-canary
```

`modal app stop` is destructive for that canary deployment and therefore needs
separate approval. It does not target either Studio v2 application, the shared
Volume, or the shared Secret. Redeploy the canary modules after a correction;
do not rename or stop the v2 applications as part of v3 rollback.
