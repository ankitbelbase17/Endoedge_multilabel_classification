# Endo_edge v2 training

## Launch

```bash
cd /iopsstor/scratch/cscs/dthapa/EndoEdge
/iopsstor/scratch/cscs/dthapa/envs/endoedge_train/bin/python scripts/harness.py
```

The harness picks the two GPUs with the most free memory (override with
`--gpus 1,0`), runs `full_fp16 -> lora_r32 -> qlora_int4` in order, and
relaunches any run that dies. `--status` prints progress and the wandb URLs.

## What the dataloader emits

`reports/schema_key_presence.csv` is the source of truth. Each record carries
the nine-key target rebuilt from its `val_*` columns and the list of keys the
annotation establishes (`has_* == yes`).

Every batch mixes two conditions:

* **unpaired** — the system turn is one of 25 role prompts, nothing more. The
  model has to work out for itself which fields the image supports. This is
  what inference looks like.
* **paired** — the same role prompt, extended with an explicit request for
  exactly the keys this sample establishes, and an instruction to leave the
  rest null.

The role prompt is drawn once per batch; the paired flag is drawn per sample
as a Bernoulli(0.5), so the 50/50 split is approximate by construction rather
than an enforced quota. Both draws are a deterministic function of
`(seed, global_step)`, so a resumed run reproduces the schedule it would have
had.

Loss is taken over the assistant JSON only; the prompt, image tokens and the
generation header are masked to -100. Verified: decoding the unmasked span
returns the target byte-for-byte.

## The three runs

| run | mode | precision | lr | optimizer | notes |
|---|---|---|---|---|---|
| `full_fp16` | full fine-tune | fp16 + GradScaler | 1e-5 | AdamW8bit | FSDP FULL_SHARD |
| `lora_r32` | LoRA r=32 a=64 | bf16 | 1e-4 | AdamW | DDP |
| `qlora_int4` | QLoRA nf4 + LoRA r=32 | bf16 compute | 2e-4 | AdamW8bit | double quant |

All three start from the **base** Qwen3-VL-8B-Instruct, not from each other —
they are an ablation, not a curriculum. 5 epochs each, 22/GPU x 2 GPUs = 44
global batch, checkpoint every 250 steps.

### LoRA rank

r=32, alpha=64 on all seven linear projections, vision tower frozen. The output
space here is a short constrained JSON over a closed vocabulary, so the task
needs far less capacity than open-ended instruction tuning; r=8-16 would
probably suffice and r=32 leaves headroom. Raise it only if `train/loss_ema`
plateaus above the LoRA run's own validation loss.

## Decisions and risks

1. **fp16 for the full fine-tune, as specified.** GH200 is Hopper and bf16 is
   the safer choice for a full 8B fine-tune — fp16 needs loss scaling and can
   still diverge. GradScaler is wired in. Switch `precision: bf16` in
   `configs/train_v2.yaml` if you see the scaler backing off repeatedly or
   `train/grad_norm` spiking to inf.
2. **8-bit Adam for the full fine-tune.** With plain AdamW the static state is
   ~72 GB/GPU across two GPUs; the login node has ~46-57 GB free per GPU with
   other tenants resident. 8-bit Adam brings it to ~40 GB. This is a deviation
   from a textbook fp16 full fine-tune, made to fit the available memory.
3. **Login-node training.** As requested, but the GPUs are shared: at the time
   of writing GPU3 was 71% occupied by another tenant and host RAM was 695/856
   GB used. A co-tenant growing their allocation will OOM this run. The harness
   treats that as a crash and resumes from the last checkpoint, so it is
   survivable but wasteful. `sbatch` on a compute node would be the reliable
   path.
4. **Checkpoint rotation.** Full-FT states are ~32 GB; `keep_last_checkpoints:
   3` keeps the newest three. LoRA/QLoRA also export a small `adapter/`
   directory at every save, which is not rotated away.
5. **Vision tower frozen** in all three runs. The visual encoder already
   separates these classes well and unfreezing it triples the memory.
