# Endo_edge — project state

Instruction fine-tuning `Qwen/Qwen3-VL-8B-Instruct` to read a GI endoscopy frame and
emit a single unified JSON report. Three source corpora, one target schema.

Read this file first when picking the work up in a new session.

---

## 1. Layout

| Path | What it is |
|---|---|
| `src/endoedge/` | library: schema, records, prompts, dataset, collate, sampling |
| `src/endoedge/dataset_v2.py` | **live** dataset — `RecordV2`, `BalancedSourceSampler`, `PairedCollator` |
| `src/endoedge/prompts_v2.py` | **live** prompts — 25 roles, `PromptSampler`, `paired_suffix()` |
| `src/endoedge/schema.py` | ⚠️ still the **v1** 6-key schema. Not used by training. Stale. |
| `scripts/train_v2.py` | the trainer (single entry point) |
| `scripts/harness.py` | chains runs, atomic state, auto-resume from newest checkpoint |
| `scripts/13_key_presence_csv.py` | regenerates `reports/schema_key_presence.csv` |
| `configs/train_v2.yaml` | all training knobs |
| `configs/target_schema_v2.json` | draft-07 schema: sparse training target at the root, dense annotation record under `definitions` |
| `reports/schema_key_presence.csv` | **source of truth for training** (29,938 rows) |
| `run_chain.sh` | login-node launcher (use with `setsid`) |
| `run_chain.sbatch` | compute-node launcher — **preferred**, see §6 |

Not in git: `data/` (12 GB of frames), `runs/` (checkpoints, ~19 GB each), `logs/`.
Re-fetch the corpora with `scripts/00_download.sh`, `00b_download_hk.sh`, `00c_download_limuc.sh`.

Environment: `/iopsstor/scratch/cscs/dthapa/envs/endoedge_train/bin/python` (CPython 3.12).
The system `python3` is 3.6 and will not run any of this.

---

## 2. The data — what was actually established

29,938 images: GastroVision 8,000 + HyperKvasir 10,662 + LIMUC 11,276.
(LIMUC ships the same 11,276 images in two directory layouts, 22,552 files total.)

**The single most important finding: the corpus is a strict partition.**
Every image falls into exactly one content axis, and *no image carries two*:

| axis | images |
|---|---|
| finding | 9,284 |
| landmark | 8,863 |
| normal | 6,105 |
| procedure | 2,495 |
| prep quality | 1,925 |
| instrument | 1,266 |

Any two of those together: **0 images**. So **0 images have all 9 keys populated** —
there is no joint supervision to be had, and none can be manufactured.

Filling `landmark` on finding images by clinical rule was considered and **rejected**:
4 of the 11 landmark tokens bake normality into the source class (e.g. "normal mucosa
and vascular pattern in the large bowel" → `large_bowel_mucosa`), and all 5,171 graded
LIMUC rows are Mayo 1–3 where vascular-pattern loss is definitional. Only 6 images
(hemorrhoids) would survive the rule. Not worth it, and wrong for the rest.

v1 → v2 remap: 54 source classes → 43 target signatures with **0 within-dataset
collisions** (lossless). All 29,938 targets validate against `configs/target_schema_v2.json`.

`configs/target_schema_v2.json` carries both forms and keeps them distinct: the
**root** is the sparse training target (§3) and `definitions.annotation_record` is
the dense nine-key form the CSV pipeline works with. All 29,938 images validate
against both, 0 failures.

---

## 3. Training target: sparse JSON, not nulls

Unsupported keys are **omitted from the assistant turn**, not emitted as `null`.
Because those tokens never appear in the target string, they never enter the
cross-entropy at all — the masking is structural, so no separate loss mask is needed.

```
gv/Accessory tools → {"instrument_present": true, "landmark_certain": false}
```

The model therefore learns a variable key set, which is exactly what the paired
prompt teaches explicitly.

**Prompting.** 25 system-prompt roles, sampled stochastically per sample.
**75 % of each batch is "paired"**: the user turn names the specific keys this
sample's annotation supports (read from the CSV) and asks for only those.
The remaining 25 % is open-ended. Measured live: 0.77 against a 0.75 target.

**Batching.** `BalancedSourceSampler` round-robins three per-source pools so every
batch holds roughly equal counts from gastrovision / hyperkvasir / limuc.
Measured live on a 22-sample micro-batch: gv=8, hk=7, limuc=7.

**Label masking.** `n_response = len(tok(text_full)) - len(tok(text_prompt))`, valid
because the generation prompt is an exact token prefix of the full text.

**Visual token budget.** `max_pixels = 768*768` (≤576 visual tokens), `min_pixels = 128*128`.

---

## 4. The two runs

Full fine-tuning was dropped. Only LoRA and QLoRA, **both training the vision encoder**.

| | `lora_vis_r32` | `qlora_vis_int4` |
|---|---|---|
| base | bf16 | nf4 double-quant |
| adapters | r=32 α=64 on q/k/v/o/gate/up/down | same |
| vision tower | bf16, **trainable** | kept out of quantization via `skip_modules`, **trainable** |
| adapter LR | 1e-4 | 2e-4 |
| vision LR | 2e-5 | 2e-5 |
| optimizer | `adamw_8bit`, two param groups | same |

Trainable: 87.3 M adapters + 576.4 M vision = **663.7 M** of 8.85 B (0.99 % + tower).

PEFT freezes everything outside the adapters, so training the vision tower means
explicitly setting `requires_grad = True` back on `model.visual.*` **after**
`get_peft_model`. Two optimizer groups exist because randomly-initialised adapters
and a pretrained full-rank tower must not share a learning rate.

**bf16, not fp16.** fp16 mixed precision needs fp32 master weights (GradScaler
unscales into them) — ~80 GB on one GPU with no FSDP. Not viable here.

Batch: micro-batch 22 × accum 2 = **effective 44**. 3 epochs. 529 steps/epoch,
**1587 total**. Gradient accumulation uses DDP `no_sync()` on non-final micro-batches.

---

## 5. Status

`lora_vis_r32` was at step ~227/1587 when last observed, loss EMA 0.041, healthy
grad norms. Checkpoints at 100 and 200 on disk.

wandb: `https://wandb.ai/ankitbelbase034-pulchowk-campus/Endoedge`
run ids `endoedge-lora-vis-r32-v4`, `endoedge-qlora-vis-int4-v4`.
Credentials live in `/users/dthapa/.config/endoedge/wandb_api_key` (mode 600,
deliberately outside the repo). The harness reads it into the env. **Never commit it.**

⚠️ **wandb run ids are pinned with `resume="allow"`.** Reusing an id whose step
counter is already ahead makes wandb silently discard every new metric
(`Tried to log to step N that is less than the current step M`). That is what the
`-v2`/`-v3` suffixes were burned on. If metrics stop appearing, bump the suffix.

---

## 6. Known problem: do not run on the login node

Measured on `clariden-ln004`, a shared login node:

- healthy rate **12.5 s/step**
- but two thrash windows where single steps took 5–30 min (worst: **30.5 min**)
- 227 steps took 2 h 40 m; 31 of those steps ate 1 h 52 m

Cause: the login-node GH200s are shared and unmanaged. When another user's process
becomes co-resident, GH200 does not OOM — it silently migrates pages over
NVLink-C2C to host memory, which is a ~150× slowdown. It snaps back when they leave.
Corroborated by wandb's own NVML sampler throwing `DeadlineExceeded` inside exactly
those windows.

**Use `sbatch run_chain.sbatch`** (1 node, 1 exclusive GPU, 64 CPUs, 12 h on `normal`,
`--requeue`). At the healthy rate LoRA finishes in ~5.5 h. The harness resumes from
the newest checkpoint, so a wall-clock timeout just needs a resubmit.

---

## 7. Resuming after an interruption

```bash
sbatch run_chain.sbatch                    # preferred
# or, on a login node (worse — see §6):
setsid nohup ./run_chain.sh > runs_harness.out 2>&1 &
```

The harness reads `runs/harness_state.json`, finds the newest
`runs/<run>/checkpoint-*`, and continues. It gives up after 3 attempts with zero
progress. `python scripts/harness.py --config configs/train_v2.yaml --status` prints
the state without launching anything.

Plain `nohup ... &` does **not** survive the session's process-group teardown —
`setsid` is required. Verify with `ppid=1`.

---

## 8. Open items

- `src/endoedge/schema.py` is still v1 (6 keys). Training does not read it, but it
  should be brought to v2 before anyone trusts it. `configs/target_schema_v2.json`
  is the authority in the meantime.
- `jsonl/*.jsonl` are v1-era and stale. Training reads the CSV, not these.
- Each checkpoint is **19 GB** because `get_state_dict` serialises all 8.85 B base
  params although only 663.7 M are trainable. Saving trainables only would cut it ~7×.
  DCP loads by key, so a narrower request still reads an old full checkpoint fine.
- Paired/unpaired is sampled, not alternated — a given image may never be seen with
  its paired prompt. Deterministic alternation would close that gap.
- 243 gradeable-but-ungraded rows: `grade` should arguably be masked for them.
- 10 LIMUC contradictory pairs and 1 GastroVision train/val md5 duplicate, not dropped.
- No export path yet for GTX 1080 deployment (needs fp32 or GGUF; bf16 will not run
  on SM 6.1).

---

## 9. Gotchas that cost real time

- **Triton JIT needs C headers.** Both venvs lacked them; `/usr/include/python3.6m`
  is the wrong version. Fixed by symlinking the uv-managed CPython 3.12.13 headers as
  a single directory symlink (`ln -s "$B" "$D"` — globbing the contents breaks
  `cpython/pymem.h`). Without this, every run dies.
- `HF_HUB_DISABLE_XET=1` is required or downloads fail asking for `hf_xet`.
- The source corpus at `/iopsstor/scratch/cscs/dbartaula/Endo_edge` belongs to another
  user and is **read-only**. Paths are repaired at read time; never write there.
- `num_workers: 64` exceeds the node's rational max (48–64 CPUs) and PyTorch warns
  about freezes. 32 is the working value, with an automatic fallback in the trainer.
