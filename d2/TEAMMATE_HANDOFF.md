# D2 teammate handoff

**Status date:** 2026-11-27  
**Scope:** VERL-X / ULTRON formal D2 preparation; this is not a D2 training run.

## Current status

The separate `d2/` workspace contains reusable, objective-neutral PyTorch training infrastructure. It supports JSONL tokenized rows, prompt and padding masks, a caller-supplied loss function, seeded data shuffling, validation, per-epoch model/optimizer checkpoints, resolved configuration, and JSONL loss logs.

The infrastructure was exercised with synthetic CPU data and a dummy loss. The two CPU tests passed on Turing (Python 3.12.3, PyTorch 2.6.0+cu124; CUDA hidden). This verifies the trainer mechanics only; it is not evidence of the formal D2 loss, GPU training, or D2 model results.

## Formal-method status: blocked on the authoritative specification

Accessible teammate guides identify the formal comparison as D2 versus formal D1, describe D2 as a separate termination-aware method, and mention a 256-token distance from each row's own stopping point. They point to a signed methodology for the rationale. The available proposal discusses QLoRA/GRPO ablations but does not specify the official D2 objective. No released authoritative D2 specification was found in the currently accessible project materials.

The following are therefore unresolved and deliberately absent from `experiment.json`:

- Exact D2 loss equation, coefficients, reduction, and required inputs.
- How the 256-token criterion is applied, including labels, masks, and edge cases.
- Starting model/checkpoint and immutable revision.
- Dataset sources/revisions, split and preprocessing pins.
- Training hyperparameters, environment lock, and seed.
- Formal D1 comparison artifact and matched evaluation protocol.
- Run-specific training/evaluation allocation authorization.

**Needed from the team:** the released, signed VERL-X / ULTRON D2 methodology document (or authoritative repository URL plus commit/tag), including the objective and training recipe. Once received, its revision can be recorded in `experiment.json`, then the exact objective and deterministic CPU tests can be implemented. Formal training should wait for that source and verified run configuration/authorization.

General user-reported verbal permission to proceed with research is recorded as such; it does not establish the missing objective or run-specific resource authorization.

## Files in this handoff

- `training.py` — reusable trainer; accepts an explicit objective callable and does not define D2.
- `test_training.py` — synthetic CPU infrastructure tests; dummy loss is not D2.
- `experiment.json` — formal experiment intake record; unknown values remain `null`.
- `README.md` — current research evidence, limitations, and workflow notes.
- `Test-ArtifactPins.ps1` — read-only artifact hash verifier.
- `Test-TrainingReadiness.ps1` and `Test-TrainingReadiness.Tests.ps1` — input/pin readiness utilities and their synthetic checks. They are existing files, not newly run as part of this handoff.

## Preservation and reproducibility

This handoff is separate from the supplemental Qwen D1 experiment. It does not modify D1 data, checkpoints, inference outputs, or reports. No D2 GPU job has been submitted. Keep the null fields in `experiment.json` unresolved until backed by the authoritative team source; do not substitute the supplemental Qwen LoRA recipe for formal D2.

The companion ZIP contains the seven D2 workspace files above, this report, and a SHA-256 manifest for the packaged files.
