# Endo_edge — data pipeline

Data processing and PyTorch `DataLoader` setup for instruction-tuning
`Qwen/Qwen3-VL-8B-Instruct` on GastroVision, HyperKvasir and LIMUC, against a
single unified JSON response schema.

No model weights are touched — only the processor — so the whole check runs on
a login node.

## Layout

```
src/endoedge/
  schema.py      target schema, closed vocabularies, validation, grouping keys
  config.py      DataConfig / ProcessorConfig / LoaderConfig dataclasses + YAML
  records.py     JSONL reading, path repair, schema audit, leakage checks
  prompts.py     the instruction text and Qwen chat message construction
  dataset.py     EndoscopyDataset — decodes the image, renders the two texts
  collate.py     QwenVLCollator (training) / InferenceCollator (generation)
  sampling.py    inverse-frequency class-balanced sampler for the long tail
  loader.py      processor + dataset + sampler + DataLoader assembly
  reporting.py   plain-text run log
configs/data.yaml
scripts/10_check_dataloader.py
logs/dataloader_check.log
```

## Use

```bash
export HF_HOME=/iopsstor/scratch/cscs/dthapa/hf_home
PY=/iopsstor/scratch/cscs/dthapa/envs/prosync_env/bin/python

$PY scripts/10_check_dataloader.py --config configs/data.yaml
```

```python
import sys; sys.path.insert(0, "src")
from endoedge import Config, build_all, to_device

cfg = Config.from_yaml("configs/data.yaml")
processor, bundles = build_all(cfg)

for batch in bundles["train"].loader:
    out = model(**to_device(batch, "cuda", dtype=torch.bfloat16))
    out.loss.backward()
```

`to_device` drops the `meta` payload; `QwenVLCollator.strip_meta(batch)` does
the same without moving anything.

## Decisions worth knowing

**Paths are repaired at read time.** The JSONL rows point at
`/iopsstor/scratch/cscs/dbartaula/Endo_edge`, which is read-only from this
account. `records.repath` rewrites any path under a configured stale root onto
`data.root` as rows are read. Nothing on disk is rewritten and the JSONL does
not need regenerating. Add roots to `data.stale_roots` if the corpus moves
again.

**Loss covers the assistant JSON only.** Everything before it — system turn,
image tokens, instruction, the `<|im_start|>assistant` header — is masked to
-100. The response span is found arithmetically:

```
n_response = len(tok(text_full)) - len(tok(text_prompt))
```

Qwen3-VL's chat template makes the generation prompt an exact string prefix of
the full conversation, and tokenising that prefix yields an exact token prefix
(verified), so the difference is exactly the answer's token count. Image
expansion happens earlier in the string and cancels, so this is computed on the
cheap un-expanded text. Pass `verify=True` to the collator and it decodes the
surviving labels and asserts they equal the target JSON — a template change
then fails loudly here instead of quietly mistraining. The check script always
runs with it on.

**Padding side matters.** Training pads right, so the answer sits at
`[L - n_response, L)` in every row, which is what the mask assumes.
`InferenceCollator` switches to left padding because generation reads the last
position. They share one tokenizer object, so the check script restores
`padding_side = "right"` after building an inference batch — do the same if you
interleave them.

**The visual token budget is set explicitly.** Qwen3-VL uses patch 16 with
merge 2, so one visual token covers a 32×32 px block and the ceiling is
`max_pixels / 1024`. The checkpoint default is 16.7 Mpx — about 16k visual
tokens — which one 1920×1072 GastroVision frame would happily use. The config
pins `max_pixels = 768*768` → 576 visual tokens, with `max_length = 1024`
leaving 448 for text. Measured: LIMUC 352×288 → 99 tokens, GastroVision
768×576 → 432, 1920×1072 → 544.

Overflow is never silently truncated. Cutting from the right would delete the
answer, so `on_overflow` is `error` by default; `skip` drops the offending rows
and re-encodes, `warn` proceeds.

**`landmark_certain` is load-bearing.** All three corpora are single-label: an
image names either a landmark or a finding, never both. For a finding image the
anatomy is *unknown*, not absent — `landmark: null` with
`landmark_certain: false`. Training those as "no landmark" would teach the model
that a finding implies the absence of anatomy. Any masked loss over the landmark
head must consult this flag rather than the null. `schema.validate` enforces the
pairing in both directions, along with landmark↔tract consistency and
grade↔finding validity.

**Long tail.** `ulcerative_colitis` has 6,022 images; `ulcer` and `hemorrhoids`
have 6. `sampling.build_sampler` weights each record by
`(1 / count(class)) ** alpha` over `balance_key`, normalised to mean weight 1.0.
`alpha=0` is the natural distribution, `1` is uniform, and the default `0.5` is
inverse-sqrt frequency — it lifts the tail without letting six images own an
epoch. `expected_counts` prints what balancing will do before a run starts.

This is only the data-side half. Pair it with a class-balanced or focal
objective (`sampling.effective_number_weights` shares the same counts) and read
results as macro-F1 with per-class recall, not accuracy. Set
`fold_rare_findings: true` to collapse the five sparsest types into
`other_finding` when a per-class number for them would be noise.

**Leakage.** The check reports patient-id and image-path overlap between splits;
LIMUC's 564 patient ids are the only patient metadata in the corpus and its
splits are patient-disjoint. Exact-path checks cannot see near-duplicates
*across* GastroVision and HyperKvasir, which both draw on Bærum Hospital — a
perceptual-hash pass over the combined corpus still needs to precede any
reported result. SAGE stays out of all three splits by construction.

## Environment

`prosync_env` has torch 2.12.1+cu130 and transformers 5.12.1 on 4× GH200 —
`Qwen3VLForConditionalGeneration` imports and `Qwen3VLProcessor` loads. Only the
processor files are in the HF cache; the 8B weights are not downloaded yet, so
add `--allow-patterns "*.safetensors"` to a `snapshot_download` before training.
`peft`, `trl`, `bitsandbytes`, `flash_attn` and `qwen_vl_utils` are all absent —
none are needed for the data path, but the first two are for the training script.

## Operational notes

**Run it on a compute node.** One three-split run on `clariden-ln002` died with
`DataLoader worker exited unexpectedly` at the first train batch; the identical
command passed on re-run, and 2/4/8 workers all pass in isolation. The login
node was at 561 GB of 856 GB used with 187 GB of `/dev/shm` taken by other
tenants, so this reads as shared-node pressure rather than a pipeline bug — but
a worker dying mid-epoch would take a real training run with it. Use
`srun`, or drop `num_workers` if you must stay on the login node.

**Throughput.** 266 images/s steady state, 8 workers, batch 4 — decode plus
patch embedding, no forward or backward. The check drains the prefetch buffer
(`num_workers × prefetch_factor` batches) before timing; without that warmup the
number reads ~525 img/s, which is just the queue emptying. A Qwen3-VL-8B step is
far slower than either figure, so the data path is not the bottleneck.

**The collator forwards every processor output.** `Qwen3VLProcessor` returns
`mm_token_type_ids` alongside the obvious four, and Qwen3-VL's forward wants it.
The set moves between transformers versions, so the collator passes the whole
`BatchFeature` through and only overwrites `input_ids` / `attention_mask` /
`labels`. Don't reintroduce a hardcoded key list.
