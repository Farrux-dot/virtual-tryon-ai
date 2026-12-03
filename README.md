# Virtual Try-On AI

**Status: in progress. Model evaluation stage, not a finished product.**

The goal is to generate a realistic photo of a person wearing a chosen garment, while keeping the person's identity, the garment's design and natural body proportions.

## Progress so far

| Area | Status |
|---|---|
| Evaluation plan (8 criteria, 30 test cases) | Written, evaluation not yet run |
| CatVTON | One test run on a T4 GPU; quality defects found and investigated |
| FASHN VTON v1.5 on Modal | Official 30-step and 50-step tests ran successfully |
| Testing studio (Gradio, with sign-in) | Built for running and reviewing tests |
| IDM-VTON and OOTDiffusion | Planned, not yet tested |

## What I built around the models

- A Modal GPU backend for FASHN VTON
- A testing studio with automatic image preprocessing
- Background jobs with saved results and result recovery
- Performance monitoring and GPU session controls to manage cost
- CPU-only automated tests that need no GPU

## What did not work yet

The first CatVTON result completed in about 119 seconds but showed:

- white edges at the neckline, cuffs and hem
- blurry shoulder and sleeve transitions
- a missing small label on the garment

The investigation found a mask defect near the collar and a very tight clothing mask. Whether these cause all the defects is **not yet proven**.

Details: [CatVTON output quality investigation](docs/CATVTON_OUTPUT_QUALITY_INVESTIGATION.md)

## Speed

One recorded FASHN run on Modal:

| Stage | Time |
|---|---|
| Model pipeline setup and inference | about 22 seconds |
| Waiting before the backend started | about 17 minutes |
| Total, from submission to result | about 17 minutes 20 seconds |

This is a single run, not a benchmark. The long wait is a main problem to solve.

## Next steps

1. Build a consented set of 30 person and garment pairs.
2. Compare the models using the [evaluation plan](docs/MODEL_EVALUATION_PLAN.md).
3. Reduce the waiting time before generation.
4. Choose a model only if it meets the quality targets.

## Repository guide

| Folder | Contents |
|---|---|
| `fashn_modal/` | Modal backend and testing studio ([setup notes](fashn_modal/README.md)) |
| `notebooks/` | CatVTON experiments |
| `docker/catvton/` | Container setup for CatVTON |
| `runpod/` | FASHN evaluation scripts for RunPod |
| `docs/` | Plans, investigations and reports |
| `tests/` | Automated tests |

## Licences and privacy

This project is for research and evaluation. It uses third-party models with their own licences. The FASHN Human Parser used in the FASHN pipeline is limited to **non-commercial research and evaluation**. Check every licence before any other use.

Do not upload photos of people without their consent, and keep private images out of Git.
