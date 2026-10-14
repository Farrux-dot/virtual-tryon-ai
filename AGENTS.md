# AGENTS.md — Virtual Try-On AI

## Project posture

This repository is in **model-evaluation-first** mode. Its immediate purpose is to select (or reject) an AI virtual try-on approach through a documented, reproducible evaluation. Do not begin consumer application implementation until the evaluation decision gate in `docs/MODEL_EVALUATION_PLAN.md` is approved.

## Current scope

Allowed now:

- Plan, document, and run approved model evaluations.
- Prepare reproducible test manifests, scoring sheets, and evaluation reports.
- Compare CatVTON, IDM-VTON, and OOTDiffusion fairly.
- Build only evaluation-supporting tooling after approval.

Out of scope until explicit approval:

- Installing or downloading model weights.
- Renting, provisioning, or committing to GPU infrastructure.
- Building consumer-facing flows or selecting a frontend stack.
- Implementing authentication, checkout, catalog, upload, or other app features.

## Operating principles

1. Preserve customer identity, clothing design, and body proportions as first-class quality requirements.
2. Prefer reproducible experiments: record candidate/version, code revision, input IDs, preprocessing, prompts/configuration, seed, hardware, run time, and errors.
3. Treat comparable inputs and equivalent compute/configuration budgets as mandatory for cross-model claims.
4. Report results by clothing category and customer-photo segment; never let a strong category hide a weak one.
5. Use consented, non-sensitive evaluation data only. Do not place customer imagery or credentials in Git.
6. Keep a change log for dataset manifests, scoring rules, model versions, and decision criteria.

## Compute and reliability

- Default evaluation target: cloud GPU with at least 24 GB VRAM.
- Every run must support checkpointing or resumable batches, reconnect/recovery after interruption, and durable artifacts/logs.
- Send explicit status notifications for queued, started, checkpointed, recovered, completed, failed, and blocked runs, including the run ID and next action.
- An RTX 2060 is an optional manual fallback only after a documented compatibility check confirms VRAM, dependencies, runtime, and output quality are viable. It must not silently replace the cloud baseline.

## Evaluation workflow

1. Follow `docs/MODEL_EVALUATION_PLAN.md`.
2. Freeze the 30-case pilot manifest before scoring.
3. Generate repeat-seed runs and retain all outputs, including failures.
4. Score blind where practical, then calculate overall and segment/category results.
5. Publish a short decision report before proposing model integration or application work.

## Future direction (not implementation authorization)

Design later interfaces around modular capabilities: multi-garment try-on, multi-angle photos, interactive 3D/360 views, size recommendation, and versioned model improvement. Each module must have an independent evaluation contract and must not weaken the single-garment baseline.
