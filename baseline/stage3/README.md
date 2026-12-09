# Stage 3: unchanged Qwen baseline evaluation package

Status: **code prepared and locally CPU-tested; NO new GPU runs; NO approved benchmark/scorer supplied; NO pass@1 measured.** Supplemental to central VERL-X / ULTRON H1 (D2-vs-D1), which remains untested.

This additive directory does not overwrite the installed `baseline/evaluate_baseline.py` or `baseline/summarize_generations.py` and does not contain model weights. It assumes the BF16 patch has already been applied and successful smoke job `2528025` has been recorded.

## What can run before benchmark/GPU authorization?

On an authenticated Turing terminal:

```bash
cd ~/scratch/sandhia-qwen
python3 -B -m unittest discover -s baseline/stage3/tests -v
bash -n baseline/stage3/eval_run.sbatch
```

These are CPU-only synthetic unit tests and syntax checks. They do not execute generated solutions, contact the internet, run the model, or consume a GPU. The existing example manifest is synthetic and is **not** an approved public benchmark.

## Stop gate: seek these four approvals

1. **Benchmark:** human-approved public/nonprotected dataset, version, precise task IDs and split; neither shared protected tasks nor hidden tests should be copied into prompt JSONL.
2. **Prompt policy and scoring:** exact format, zero-shot/instruction format, token cap, one-sample greedy decoding, code extraction, expected solution format, benchmark version and an independently frozen scoring harness. Note that the current evaluator uses a Qwen user chat turn, greedy generation, and BF16.
3. **Sandbox:** an approved isolated executor for potentially untrusted generated code. **Do not execute candidate code on Turing login nodes, unsandboxed GPU jobs, or personal computers.** Scoring should be performed by the team's approved evaluator within allowed resources.
4. **GPU budget:** explicit permission for one GPU evaluation submission, account `cs541`, partition `academic`, GPU count, RAM, CPUs, time, and allowed job frequency.

Suggested candidate to seek approval for: a specified public subset of **MBPP+** through the **EvalPlus** evaluation framework, with a pinned benchmark and harness version. Official documentation: https://github.com/evalplus/evalplus/blob/master/docs/cli.md . EvalPlus strongly recommends isolated evaluation using Docker. We do not assume that Docker is available or permitted on Turing.

## Prepare an approved task manifest (no secrets)

Only after approval, obtain the sanctioned public prompts and place a JSONL file under `baseline/manifests/`, for example `baseline/manifests/approved_public_dev.jsonl`. Each row must have **exactly** `task_id` and `prompt`. IDs must match the approved benchmark's true task IDs, not invented ones:

```json
{"task_id":"<real-approved-task-id>","prompt":"<exact-approved-public-prompt>"}
```

The example above is a **schema illustration**, not a task. No test code or hidden answers belong in the manifest.

Validate it without GPU:

```bash
python3 -B baseline/stage3/validate_manifest.py --manifest baseline/manifests/approved_public_dev.jsonl
```

The printed SHA256 and count are schema evidence only, not permission to use the dataset or proof that a task is eligible.

## GPU batch script (ONLY AFTER explicit job authorization)

`eval_run.sbatch` reuses the validated BF16 `baseline/evaluate_baseline.py` and `baseline/summarize_generations.py`. It uses one GPU, four CPUs, 16 GiB RAM, and a default ten-minute Slurm limit from the existing smoke script. The *proper duration* depends on the approved task count; set an authorized `--time` when submitting. Do not run model inference on a login node.

With the actual approved manifest and resource budget substituted, the authorized job can be submitted like this:

```bash
cd ~/scratch/sandhia-qwen
mkdir -p baseline/logs baseline/runs baseline/manifests
QWEN_STAGE3_APPROVED=YES \
QWEN_STAGE3_MANIFEST=baseline/manifests/approved_public_dev.jsonl \
QWEN_STAGE3_MAX_NEW_TOKENS=256 \
sbatch --export=ALL --time=00:10:00 baseline/stage3/eval_run.sbatch
```

`QWEN_STAGE3_APPROVED=YES` is a human acknowledgment in the command, **not independent verification of authorization**. The 10-minute time shown is an example taken from the previous smoke request; change it to the explicitly approved evaluation budget. Token cap 256 is an illustrative config matching the evaluator default; freeze it before benchmarking.

The job returns a numeric ID, say `NNNN`. Replace `NNNN` with the actual job ID below:

```bash
sacct -j NNNN --format=JobID,State,ExitCode,Elapsed,NodeList -P
cat baseline/runs/eval-NNNN/generation.stdout.log
cat baseline/runs/eval-NNNN/generation.stderr.log
cat baseline/runs/eval-NNNN/generation_summary.json
cat baseline/logs/eval-NNNN.err
```

The job saves `baseline/runs/eval-NNNN/raw_outputs.jsonl`, a manifest copy and SHA256, evaluator source, Slurm metadata, hardware data, and logs. **If Slurm fails or only partial raw records exist, stop and inspect the failure, do not claim a finished benchmark.** No correctness scorer runs in this Slurm job.

## Offline generation report (never executes code)

After an **authorized and finished** run:

```bash
python3 -B baseline/stage3/combine_report.py \
  --manifest baseline/manifests/approved_public_dev.jsonl \
  --raw baseline/runs/eval-NNNN/raw_outputs.jsonl \
  --out-json baseline/runs/eval-NNNN/stage3-generation-report.json \
  --out-md baseline/runs/eval-NNNN/stage3-generation-report.md
```

This produces per-run generation metrics only; `correctness_pass_at_1` stays `null`. Counts and times are descriptive, not accuracy scores. Model loading time is not included in per-task latency. `eos_observed` is not equivalent to task completion, and reaching a token cap is not by itself proof of overlong reasoning.

## Optional EvalPlus sample export (NOT code execution)

**Only if your approved manifest contains true EvalPlus task IDs corresponding to the same frozen dataset**:

```bash
python3 -B baseline/stage3/export_evalplus.py \
  --manifest baseline/manifests/approved_public_dev.jsonl \
  --raw baseline/runs/eval-NNNN/raw_outputs.jsonl \
  --out baseline/runs/eval-NNNN/evalplus-samples.jsonl
```

This exports `{"task_id": "...", "solution": "..."}` as required by EvalPlus for self-contained solutions. A single complete Markdown code fence is stripped. Other text is preserved, not silently corrected. Review extraction and ensure the benchmark-specific prompt/code format matches your team's scorer. **Do not run `evalplus.evaluate` outside an approved isolated execution environment.** See upstream EvalPlus docs on custom samples and Docker execution.

## Trusted scorer result ingestion (requires actual tests from approved sandbox)

When the separately authorized scorer has actually run, convert its official results with a reviewed/pinned adapter into `baseline/runs/eval-NNNN/scorer-results.jsonl`, one row for **every** manifest task:

```json
{"task_id":"<real-task-id>","status":"passed"}
{"task_id":"<another-task-id>","status":"failed"}
```

Allowed statuses: `passed`, `failed`, `scorer_error`. **Do not create a fake results file or translate missing/failed infrastructure to incorrect code.** Record the actual scorer name, revision and isolation environment. The toolkit only aggregates trusted results; it cannot certify that the scorer was genuinely isolated or correct.

```bash
python3 -B baseline/stage3/combine_report.py \
  --manifest baseline/manifests/approved_public_dev.jsonl \
  --raw baseline/runs/eval-NNNN/raw_outputs.jsonl \
  --scores baseline/runs/eval-NNNN/scorer-results.jsonl \
  --scorer-name APPROVED_SCORER --scorer-version PINNED_VERSION \
  --sandbox-name APPROVED_SANDBOX \
  --out-json baseline/runs/eval-NNNN/final-metrics.json \
  --out-md baseline/runs/eval-NNNN/final-report.md
```

Pass@1 is only numeric if every manifest task has a complete successful generation and a valid scorer outcome with no scorer errors. Otherwise it stays `null`, and the report lists missing or error cases. One greedy sample per task means pass@1 is the passing fraction with that frozen scorer.

If an **approved independent stopping/completion rubric** is available, you can also include `--rubric PATH --rubric-name NAME --rubric-version VERSION`. Each rubric row must have `task_id`, `task_complete`, `premature_stop`, and `overlong_reasoning`, with booleans or JSON `null`. EOS and token cap are never substituted for rubric judgments. Do not infer completion from a generated code fence.

## Claim discipline

- **Done:** unchanged checkpoint, installed environment, successful BF16 smoke inference `2528025`, BF16 generation script and this reporting package.
- **Awaiting real run:** authorized public task manifest and GPU generation.
- **Awaiting correctness:** approved test runner in isolated sandbox, real task results, scoring and stopping rubric.
- **Not done:** distillation training, baseline pass@1, comparison, central D2-versus-D1 H1.

This package is **not** evidence of real benchmark scores. Local unit tests use synthetic records only.
