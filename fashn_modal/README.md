# FASHN Modal Evaluation Modules

This package is the maintainable extraction of the working FASHN VTON Modal
backend and authenticated Gradio Testing Studio. It supports approved model
evaluation only. Importing these modules does not deploy an application, build
an image, make a remote call, or allocate a GPU.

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

The image intentionally preserves the notebook's proven two-stage ONNX Runtime
installation: dependencies are resolved with `onnxruntime-gpu==1.31.0`, then
the runtime wheel is replaced with `1.26.0` using `--no-deps`. This unusual
sequence is retained rather than replaced with an untested dependency layout.

## Modules

- `config.py` contains the validated source revision, Modal object names,
  dependency versions, limits, and persistent paths.
- `requirements-deploy.txt` pins the Modal client version recorded by the
  working notebook; it is for a future isolated deployment environment.
- `core.py` contains pure request validation, run identifiers, status events,
  and error redaction.
- `artifacts.py` creates side-by-side comparisons, downloadable ZIP bundles,
  and durable test history.
- `backend.py` defines one L4 GPU inference function plus two CPU-only history
  and bundle functions.
- `studio_v3.py` defines the authenticated Studio v3 interface.

Each completed test stores the normalized person and garment images, generated
result, comparison, metadata, and downloadable ZIP under
`/mnt/fashn/studio_tests/<test-id>/`. Failed runs retain metadata and a redacted
error log. Missing weights or parser cache produce a `blocked` record with a
clear next action. The Studio does not retry failed GPU runs automatically.

## Local validation

These checks do not install dependencies, contact Modal, or use a GPU:

```powershell
python -m compileall -q fashn_modal tests/test_fashn_modal_migration.py
python -m unittest tests.test_fashn_modal_migration -v
```

No local package installation is part of this migration. For a future approved
deployment, create an isolated Python 3.12 environment and install
`requirements-deploy.txt` there rather than changing the project machine's
global environment.

## Deployment sequence requiring approval

Do not run these commands until deployment and possible image rebuilds are
explicitly approved.

1. Review `git diff` and confirm the notebook backup remains local and ignored.
2. Confirm the existing Modal app, Volume, secret, and function names have not
   changed in the dashboard.
3. Deploy the backend definition:

   ```powershell
   modal deploy -m fashn_modal.backend
   ```

4. Confirm the deployment defines `generate_tryon`, `list_test_history`, and
   `get_test_bundle`. Do not invoke the GPU function yet.
5. Deploy Studio v3:

   ```powershell
   modal deploy -m fashn_modal.studio_v3
   ```

6. Open the authenticated Studio, run input validation, and verify history
   without generating an image.
7. After separate GPU execution approval, run one official or authorized smoke
   test. Review the saved comparison and complete ZIP before any further cases.

