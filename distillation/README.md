# Phase 2 | Sequence distillation on WPI Turing

The [full-dataset handoff](full-dataset-handoff.md) reconciles the historical ledger, identifies the preferred review queue and gives the full-run approval and job commands. The completed smoke and its pending correctness work are documented separately in the [smoke report](final-smoke-report.md).

## Confirmed baseline

The unchanged student starting point is Qwen2.5-Coder-1.5B-Instruct. The local model config describes a Qwen2 causal LM with BF16 dtype, 28 layers, hidden size 1,536, 12 attention heads, 2 KV heads, a 151,936-token vocabulary and a 32,768-position limit.

The baseline evaluator uses local safetensors, a Qwen user chat turn and one greedy BF16 completion per task on a single CUDA GPU. It records generation timing, token counts, EOS, cap hits and manifest provenance. The Stage 3 README describes an earlier preparation stage. The later generation report records the completed 20-task MBPP+ pilot on Turing (job 2528353), following smoke job 2528025. All 20 generations succeeded. Twelve emitted EOS, eight reached the token cap, and means were 195.7 generated tokens and 4.2555 seconds per task excluding model load. Formal pass@1 and the independent stopping rubric remain pending. This is the individual Qwen experiment.

## Proposed experiment

**Question.** Does learning from a larger coder's solutions improve the unchanged 1.5B model's greedy pass@1 on the same held-out tasks? Add a matched reference-solution LoRA run if the budget allows to assess the contribution of teacher targets separately from supervised adaptation.

**Teacher and student.** Use frozen Qwen/Qwen2.5-Coder-7B-Instruct as teacher. Initialize the student from the exact local checkpoint used by the baseline. Record both snapshot revisions or file hashes, tokenizer revisions, software versions and the approved environment before running. Save the student adapter and a separate merged safetensors checkpoint. The latter can be passed to the unchanged evaluator. [Official teacher model card](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)

**Data.** Propose 200 training and 40 validation prompts derived from CodeSearchNet v2 Python. Reserve all 20 MBPP+ pilot tasks for evaluation. The manifest workflow below requires the original pilot manifest, screens overlap and binds export to review of the exact proposed split.

Generate one greedy BF16 response per training and validation prompt with a 512-token cap. Ask for a full Python function and code only. Keep the run records and revision metadata. The preparation script joins by task ID and verifies manifest and prompt hashes. It removes a single enclosing Python fence and filters capped responses, missing EOS, invalid Python syntax and completions lacking a top-level function. Counts and rejection reasons are recorded. If approved reference tests are available, use the approved isolated scorer to review teacher quality. AST parsing checks syntax only.

**Loss and optimization.** Use offline sequence-level distillation. Minimize the mean next-token cross-entropy over the teacher completion and the assistant EOS under teacher forcing. Mask the entire user prompt and assistant header. Student training consumes teacher text retokenized with the student tokenizer. The default is one epoch, a 1,024-token context cap, batch size one, eight-example gradient accumulation weighted by supervised token count, AdamW at 1e-4, and LoRA rank 16, alpha 32 and dropout 0.05 on attention projections. Skip and record overlength examples so targets stay intact. Report token-weighted validation loss. This pilot uses hard targets with no teacher logits.

## Estimated resources

| Stage | Proposed Turing request | Planning estimate |
| --- | --- | --- |
| Teacher generation | One BF16-capable GPU with at least 24 GiB VRAM, 4 CPUs, 32 GiB RAM, 30 minutes initially | Roughly 14 GiB of BF16 weights, plus KV cache and inference overhead |
| Student LoRA | One BF16-capable GPU with at least 16 GiB VRAM, 4 CPUs, 24 GiB RAM, 30 minutes initially | Roughly 3 GiB of BF16 base weights, plus activations, logits, LoRA optimizer state and merge overhead |
| Scratch | About 25 GiB free for the teacher snapshot, merged student, adapter and logs, excluding any duplicate baseline snapshot | Retain additional space if running a control or retaining multiple runs |

The drafts use `cs541`, `academic` and Turing's `gpumem` request syntax. Start with roughly 8 training prompts and 4 validation prompts for a separately approved smoke run. Estimate full-run wall time from observed prompt and training throughput and revise the request. Verify BF16 and compatibility with the installed CUDA stack on the assigned GPU. [WPI resource allocation documentation](https://docs.turing.wpi.edu/best-practices/resource_allocation/)

## Evaluation and approvals

1. Freeze the benchmark release, original manifest bytes and prompt policy, exact decoding configuration and cap from the pilot records, extraction policy, EvalPlus version, and isolated scoring environment. Retrieve job 2528353's archived outputs and verify their provenance against the original report. Complete baseline scoring before claiming a comparison.
2. Generate one greedy completion per held-out prompt from the merged student with the same baseline evaluator, prompt manifest, BF16 settings and token cap. Optionally score the teacher on a separately approved identical evaluation run. Keep evaluation generations separate from all training data.
3. Use a pinned, approved isolated evaluator for candidate execution. Report baseline and student pass@1 as passing counts out of 20 and the paired percentage-point change with task-level wins and losses. Report infrastructure errors separately and resolve them before reporting pass@1. Include EOS, cap hits, token counts and latency as descriptive metrics. Treat 20 tasks as a pilot and freeze a larger disjoint evaluation set before making broader claims.
4. Approve the prompt source, version and splits, overlap review, checkpoint revisions and any weight acquisition, the pinned runtime and any package installation, and each GPU budget/submission. Approve the benchmark policy and sandbox before correctness scoring. Confirm separately whether the reference-solution control and teacher evaluation are in scope.

## Transfer and CPU checks

Connect to the WPI network or GlobalProtect VPN. Run these from Windows PowerShell, replacing the username and adjusting the remote project path if the baseline already lives elsewhere.

```powershell
Set-Location C:\Users\sandh\qwen-distillation
$turing = 'YOUR_WPI_USERNAME@turing.wpi.edu'
ssh $turing 'cd ~/scratch/sandhia-qwen && test -f baseline/evaluate_baseline.py && test ! -e distillation'
if ($LASTEXITCODE -ne 0) { throw 'Check the remote project path and destination first.' }
scp -r .\distillation "${turing}:scratch/sandhia-qwen/"
if ($LASTEXITCODE -ne 0) { throw 'Transfer failed.' }
ssh $turing
```

In the Turing shell, verify the transferred scripts, run the lightweight tests, and check for the archived pilot manifest. A missing manifest blocks real data preparation until the original bytes can be recovered. [WPI SSH and SCP examples](https://docs.turing.wpi.edu/examples/)

```bash
cd ~/scratch/sandhia-qwen
python3 -B -m unittest discover -s distillation/tests -v
bash -n distillation/teacher_generate.sbatch
bash -n distillation/train.sbatch
sha256sum baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl
```

The expected pilot SHA-256 is `d1fdbfc6bed50c3394d93460033d0d6e64296967a304da894e296aecda56fe0f`. The transfer copies only the Phase 2 directory and relies on the existing Turing baseline evaluator.

## Dataset selection and review

Use the official **CodeSearchNet v2 Python archive**, pinned by its SHA-256 after acquisition. Its function signatures and docstrings provide source material for short Python implementation prompts. GitHub licenses the CodeSearchNet project code and documentation under MIT. Corpus entries retain upstream terms, so this pilot restricts selection to source files verified as MIT at the archived revision. Keep applicable copyright and license notices with the provenance and any redistribution as required by the approved license review. [Official corpus and schema](https://github.com/github/CodeSearchNet#data-details) · [Python v2 archive](https://s3.amazonaws.com/code-search-net/CodeSearchNet/v2/python.zip) · [Upstream license records](https://github.com/github/CodeSearchNet/tree/master/resources)

Run the CPU-only audit on the verified local archive to produce an inventory and unverified license leads. The script streams the train and valid shards from the ZIP and reads only the primitive container opcodes observed in the protocol-3 license index. The index maps repositories to lists of license path/text pairs. The report records counts, SHA fields, up to three example source URLs per revision group, and commit-pinned license paths to check when the URL commit and record SHA agree. Its MIT signal uses representative license clauses. Check both the license file and every selected code file and docstring at the archived commit, including file headers, nested licenses and vendored content. Resolve multiple notices individually. [SPDX MIT text](https://spdx.org/licenses/MIT.html)

```powershell
Set-Location -LiteralPath 'C:\Users\sandh\qwen-distillation'
py -3.12 -B .\distillation\audit_licenses.py `
  --archive 'C:\Users\sandh\Downloads\python.zip' `
  --archive-sha256 '7223c6460bebfa85697b586da91e47bc5d64790a4d60bba5917106458ab6b40e' `
  --report .\distillation\license-candidates.json
```

Use a fresh report filename for subsequent runs. Review the findings before creating `mit-repos.json`. The manifest preparer expects a nonempty JSON object whose exact, case-sensitive `owner/repo` keys match the archive's `repo` field and whose values are nonblank evidence strings. Including a key admits all rows from that repository into candidate filtering, so confirm coverage again for every row selected into the review plan. The audit report itself is an inventory and provides no approval.

1. Approve the dataset source and acquire the official archive. Record its SHA-256 and the exact Python version used for preparation. Create a JSON object mapping eligible `owner/repo` keys to evidence strings documenting MIT licenses at the source revisions and coverage of the selected files. Include enough repositories from both upstream partitions. Verify the evidence against the source links in the plan.
2. Use the original MBPP+ pilot manifest and verify the checksum above. Generate a review plan from the local ZIP. The script ranks candidates by a fixed seeded hash of their source URL IDs and draws 200 from upstream `train` and 40 from `valid`. It uses signatures and bounded docstrings from parseable standalone functions and leaves the upstream test partition unused. Both splits reject matching pilot task IDs, normalized entry-point names, and substantial lexical overlap with the pilot problem descriptions. The script reads the direct call in each pilot's `assert` example and falls back to a `def` header when no matching assertion is present. Missing or ambiguous entry points stop selection with the affected task ID. Description comparison strips assertion and definition lines and common instructional prefixes before comparing tokens. The script also excludes overlapping repository names across splits, repeated IDs and names, identical solution ASTs after removing the docstring and function name, and high normalized text similarity between candidates.
3. Review every selected candidate against all 20 pilot tasks. Compare the behavior described in the frozen prompts, the entry points, the source functions linked in the plan, and the corresponding reference implementations from the approved EvalPlus release when needed. Reject paraphrases and equivalent problems with different names or wording, which automated lexical checks can miss. Also reject prompts that require project context, embed tests or solutions, or fall outside the intended task scope. Check that related problem families stay within a split. Put rejected candidate task IDs in a JSON array, pass it as `--exclude`, and regenerate a fresh plan until all 240 rows clear review.
4. Record the reviewer, approved plan hash, archive hash, license evidence and exclusions. Rerun with the same inputs and the approved plan hash to export. This writes UTF-8 JSONL with exactly `task_id` and `prompt` for the teacher, plus a separate provenance file with source URLs and output hashes. A changed plan requires a new review. The existing teacher-output join in `prepare_data.py` runs after teacher generation.

```bash
pilot=baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl
archive=/absolute/path/to/approved/python.zip
archive_sha=REPLACE_WITH_RECORDED_SHA256
args=(--archive "$archive" --archive-sha256 "$archive_sha"
      --evaluation-manifest "$pilot" --licenses /absolute/path/to/mit-repos.json)
# If review rejects candidates, add --exclude /absolute/path/to/rejected-ids.json
# to args before generating and approving the revised plan.
python3 -B distillation/prepare_manifests.py "${args[@]}" --review-plan review-v1.json
# After sign-off, use the recorded approved hash for this exact plan.
python3 -B distillation/prepare_manifests.py "${args[@]}" \
  --approved-plan-sha256 REPLACE_WITH_APPROVED_PLAN_SHA256 \
  --out-dir distillation/manifests
```

The dataset and overlap review remain pending. Teacher weights, the pinned runtime, GPU submissions, and isolated benchmark scoring retain the separate approvals above.

## Draft commands for approved runs

From the Turing project root, use an absolute path to the approved Python executable. The reused generation evaluator requires Python 3.12.3 and PyTorch 2.6.0+cu124. Verify the approved training runtime also has compatible Transformers and PEFT. The scripts expect local snapshots and do not fetch dependencies.

```bash
export KD_PYTHON=/absolute/path/to/approved/python
export KD_TEACHER_DIR=/absolute/path/to/pinned/local/teacher
export KD_STUDENT_DIR="$PWD/model"  # Confirm this is the exact baseline snapshot.
export QWEN_DISTILLATION_APPROVED=YES  # Set only after explicit approval.
KD_MANIFEST=distillation/manifests/train.jsonl sbatch distillation/teacher_generate.sbatch
KD_MANIFEST=distillation/manifests/validation.jsonl sbatch distillation/teacher_generate.sbatch
```

Use the actual successful job IDs in place of TRAIN_JOB and VALIDATION_JOB. The two teacher runs archive the exact manifest bytes used for generation.

```bash
train_run=distillation/runs/teacher-TRAIN_JOB
val_run=distillation/runs/teacher-VALIDATION_JOB
export KD_DATA_DIR=distillation/data/pilot-v1
python3 -B distillation/prepare_data.py \
  --train-manifest "$train_run/manifest.jsonl" --train-raw "$train_run/raw_outputs.jsonl" \
  --validation-manifest "$val_run/manifest.jsonl" --validation-raw "$val_run/raw_outputs.jsonl" \
  --evaluation-manifest baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl \
  --out-dir "$KD_DATA_DIR"
# Review provenance, accepted counts and the approved training budget before submitting.
sbatch distillation/train.sbatch
```

Inspect the training Slurm exit state and `distillation/runs/student-JOB/metrics.json` before using `merged/` for evaluation. The scaffold writes final weights only. An interrupted smoke or pilot run requires a fresh job.
