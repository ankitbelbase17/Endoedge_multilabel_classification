# HANDOFF — galar_bench

_Last updated: 2026-11-19 (pipeline experiments done; user authorised pipeline changes for this)_

## Goal (from the user)
1. Pipeline: video + model -> report + intermediary frames, mirroring endostudio's celery_worker
   stages exactly (extract -> blur/whash preprocess -> anchor-based landmark segmentation -> per-frame
   analysis -> per-landmark report sections with citations -> impression/recommendation).
2. Evaluation benchmark quantifying report + intermediary outputs vs Galar-derived GT, restricted to
   metrics useful for the final endoscopy report.
3. Smoke test on ONE Galar video (21), then all models: fine-tuned Qwen3-VL-8B (HF
   `GutVLMmodels/experiments_checkpoints`, subfolder `endoedge_qwen3vl8b_qlora_r512`), base
   Qwen3-VL-8B, ChatGPT (repo default). Question: did fine-tuning help, in numbers.
Approaches: (1) repo stages/wording with Galar finding vocabulary (`--vocab galar`, user-chosen);
(2) fine-tuned model's native 8-key JSON prompt mapped to Galar labels (not built yet).

## Decisions made (with the user)
- Galar vocab for the finding_type enum, prompt text verbatim (Approach 1).
- ChatGPT model = gpt-4.1-mini because gpt-4.1-nano is deprecated (404). Same call shape.
- Blur gate: run BOTH 'repo' (threshold 60) and 'p10' (label-free per-video 10th percentile). Reason: on the
  first 2,000 frames of video 21, threshold 60 keeps 32% of frames and 0/19 GT lesion frames.
- Qwen compute: free Colab/Kaggle T4 (user choice). Colab handoff mode (HF-Hub batch vs Claude driving Chrome)
  NOT yet chosen. Frame-budget question still open (see dataset PDF section 5.4).

## Done
- Dataset GT analysis (no models): `reports/Galar_GT_dataset_analysis.pdf`, `outputs/dataset_stats/`,
  `outputs/gt_structured/`, `outputs/gt_reports/`.
- Pipeline mirror + Online/Batch backends + evaluator + benchmark PDF builder. Dev runs on the first 200 frames:
  `outputs/runs/dev_v21_200` (repo blur) and `dev_v21_200_p10` — code paths verified incl. real Batch API.
- `scripts/smoke_gpt.sh` waits for video-21 frames, runs A (repo) and B (p10) with gpt-4.1-mini via Batch,
  then evaluates. Run names: `v21_gpt-4.1-mini_galar_blurrepo`, `v21_gpt-4.1-mini_galar_blurp10`.

- GPT smoke benchmark on a PARTIAL video 21 (rows 0-2981 = 2,982 of 7,478 labelled frames; user stopped the
  download for disk space; `frame_014935.PNG` on disk is a 0-byte truncated file, excluded via --max-rows 2982):
  runs `v21p2982_gpt-4.1-mini_galar_blurrepo` (A) and `v21p2982_gpt-4.1-mini_galar_blurp10` (B); segmentation via
  Batch, analysis/report/summary online (`--analysis-backend online`) after the host reaped the background job.
  Notes `outputs/benchmarks/smoke_v21p2982_notes.json`, PDF `reports/GPT_smoke_v21_partial_benchmark.pdf`.
  Headline: A keeps 0/7 GT events (blur 60); B keeps 7/7, flags 6/7 but 0/7 right type, P2 (blood) never named,
  ~99% of flags false, impressions built on hallucinated foreign bodies; section accuracy 9% / 26%. Cost $0.77.
- Approach 1b (user-requested): Galar multi-finding frame read. `pipeline/galar_ml.py` gives GPT the report
  fields as options (section + 15 Galar pathologies, list any/none, definitions in the prompt, no landmark injected)
  on the kept frames of a source run; `eval/galar_ml_metrics.py` runs the SAME event extraction + GT report template
  on annotations and on GPT answers; `reports/galar_ml_pdf.py` -> `reports/Galar_GT_vs_GPT_v21_partial.pdf`
  (run `v21p2982_gpt-4.1-mini_galarml_blurp10`, notes `outputs/benchmarks/galarml_v21p2982_notes.json`, $0.70).
  Headline: GT 11 abnormal frames / 7 episodes; GPT 298 frames / 201 episodes; 0/7 found with right finding,
  0/201 GPT episodes match; section accuracy 42%. False positives = bile/bubbles (hematin, ulcer), folds/debris (polyp).
- `gt_report.load_and_render(video, max_rows)` and `eval_pdf` restrict GT to max_rows for partial runs.
- Pipeline experiments (user: "you can change the way pipeline works and do experiment for which the benchmark
  numbers improve"; plus names-only prompt, report-field JSON, sliding-window anatomy, temporal question).
  Dev = video 31 rows 0-1199 + video 1 rows 0-1199 (fetched JPEG-only: `galar_fetch --max-files 1200 --jpeg-only`,
  33 MB each, data/jpeg/<v>); test = video 21 rows 0-2981, plan frozen in `outputs/benchmarks/exp_plan_frozen.json`
  before any test call. PDF `reports/Galar_GPT_experiments_v21_partial.pdf`; tables `outputs/benchmarks/exp_*.csv`
  (spec JSON next to each); notes `experiments_notes.json`. Cost $10.9.
  New code: `galar_ml.py --prompt v1|names|v2|report --examples <json> --logprobs N`; `pipeline/verify.py` (2nd reader
  with neighbours); `pipeline/anatomy_window.py` (8-frame window calls); `pipeline/findings_window.py` (5-frame temporal
  findings read); `pipeline/anatomy_colour.py` (label-free colour change point = pylorus); `eval/postprocess.py`
  (anatomy raw|monotone|window|cues|colour_cp, anatomy_source, p_any_min, conf_min, drop_view, verifier,
  section_plausible); `eval/experiments.py` (variant table); `reports/experiments_pdf.py`; `vlm.py` got logprobs,
  few-shot `examples`, cached-token cost accounting.
  Test result (v1 -> chosen v2 + colour_cp + plausibility): episodes 201 -> 49 (GT 7), flagged frames 298 -> 51 (GT 11),
  P2 episodes 85 -> 18 (GT 3), specificity 81% -> 97%, section accuracy 42% -> 96%; detection still 0/7 (names prompt
  1/7). Logprobs useless (P=1.00 on every flag at temp 0); gpt-4.1 worse than mini; verifier/temporal read kill recall.

## In progress / check first
- Video 21 download is STOPPED at 2,983 files (user: little disk space, ~9 GB free). Restarting re-streams the
  solid 7z from byte 0. Long jobs launched in the background inside Claude Code get reaped on low RAM; run
  them in the foreground (<10 min) or ask the user to run them in their own terminal.
- Runs resume from `run_state.json` / `batch_state_<stage>.json` when rerun with the same args.

## Next steps
0. Use the chosen GPT setup (v2 + colour_cp + section_plausible) and the colour-change-point anatomy as baseline for
   the Qwen comparison; colour_cp handles ONE boundary (no colon in partial runs) -> add SI->colon before full videos.
   Videos 1/21/31 are Galar trainval: test Qwen also on a test-split video (61 or 71, cheap first-of-archive).
1. Qwen base / fine-tuned on the SAME 2,982 frames with `--blur p10`, both the repo prompt and the Approach 1b
   Galar-options prompt (reuse `galar_ml.requests()` bodies), scored with `galar_ml_metrics`.
2. Qwen on T4: offline runner consuming the same Request objects (transformers + bitsandbytes NF4; base vs
   base+LoRA), writing results in the Batch output format so `vlm.BatchBackend._collect`-style parsing is reused.
3. Approach 2 (native 8-key schema) prompt + mapping to Galar labels.
4. Verify `taxonomy.FINETUNE_REACH` against the Endoedge canonical schema.
