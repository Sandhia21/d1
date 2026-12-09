# VERL-X / ULTRON D2 preparation

The November 2026 teammate handoff and individual progress guide identify H1 as D2 versus formal D1 and describe D2 as withheld and untrained at the time of those records. They mention a 256-token distance criterion from the row's own stopping point and point to the signed methodology for its rationale. The available team-review proposal is a draft covering QLoRA and GRPO ablations and leaves exact checkpoints open. Searches of local Git refs, the available files and accessible Pages did not locate a released, signed D2 methods specification. The Qwen LoRA pilot compares the original Qwen student with its adapted checkpoint. Its artifacts remain in the supplemental workspace. [Stage 3 handoff](../baseline/stage3/README.md) · [Supplemental dataset handoff](../distillation/full-dataset-handoff.md)

| Area | Evidence and status |
| --- | --- |
| Registered comparison | D2 versus formal D1 is documented in the handoffs. The formal D1 checkpoint and recipe are unverified. |
| D2 starting checkpoint and implementation | Model, revision, codebase and runtime are unverified. |
| Training objective | Objective, reference or teacher roles, inputs, masking or reward rules, and hyperparameters are unverified. |
| Data | Source revision, eligible splits, preprocessing and overlap rules are unverified. |
| Evaluation | Task set, prompt format, decoding, metric, and correctness environment are unverified. |
| Execution | Training and evaluation resource authorization is unverified. No D2 jobs have been submitted. |

## Implementation sequence

1. Record the authoritative team specification and revision in [experiment.json](experiment.json). Transcribe the D2 objective, checkpoint pins, dataset rules and evaluator settings with their source references. Identify the formal D1 comparison artifact and its evidence.
2. Implement the confirmed recipe in this workspace or the team-designated repository. Add small deterministic CPU tests for the team-specified objective and data transformation, and check reproducibility against the team's documented examples when available.
3. Validate input hashes, split membership and evaluation task IDs. Record the code revision, environment, seeds and decoding settings for both arms. Store D2 outputs in a new run directory keyed by the actual job ID.
4. Submit training once the objective and compute allocation are verified. Preserve the resolved configuration, Slurm accounting, losses and checkpoint hashes. Apply the team-approved matched evaluation and archive per-task outcomes before writing an H1 conclusion.

The experiment record uses null values for unresolved inputs. It is an intake record for the formal specification and carries no runnable training defaults.

[Test-ArtifactPins.ps1](Test-ArtifactPins.ps1) verifies checkpoint, data and evaluator file pins once the team provides them. Pass a JSON array of objects with `path` and `sha256` fields using `-Manifest`. Relative artifact paths resolve from the JSON file's directory. The verifier reads and hashes the listed artifacts without running them.

[Test-TrainingReadiness.ps1](Test-TrainingReadiness.ps1) inspects the experiment record and verifies pinned input files. Run `./d2/Test-TrainingReadiness.ps1` from the project root for the current missing fields. Supply `-ArtifactManifest` to check the pinned files, including the training split manifest, and `-Experiment` to inspect a different record. `InputsComplete` indicates that required fields are present and supplied file pins match. Review the team specification and authorization independently before training. Run `./d2/Test-TrainingReadiness.Tests.ps1` for the CPU-only synthetic checks.

## PyTorch training infrastructure

[training.py](training.py) takes a model factory, optimizer factory, explicit loss callable, training configuration and separate train and validation JSONL files. Each row supplies `input_ids` and `prompt_length`. The batch exposes attention masks, unshifted labels with prompt and padding positions set to `-100`, and the original rows for objective-specific metadata. The loss callable controls alignment, masking use and reduction. The framework seeds Python, PyTorch and the training shuffle, then writes model and optimizer checkpoints, resolved configuration and per-epoch mean batch losses to a fresh output directory.

Run the synthetic CPU tests from the project root with `python -B -m unittest discover -s d2 -p test_training.py` in a PyTorch environment. The fixture loss is only for verifying infrastructure. Formal objective, model and authorization remain unresolved.
