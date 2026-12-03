# galar_bench — CLAUDE.md

Benchmark: does fine-tuning Qwen3-VL-8B (Endoedge QLoRA r512 adapter) improve VLM-generated
capsule-endoscopy reports? Compared against base Qwen3-VL-8B and gpt-4.1-nano (the model the
endostudio repo uses), scored against reports built from Galar per-frame annotations.

Read `HANDOFF.md` first for current state and next steps.

## Layout
- `galar_bench/config.py` — paths. Data lives OUTSIDE OneDrive at `C:/Users/acer/galar_data`
  (override with env `GALAR_DATA_ROOT`): `raw/labels/` (updated label CSVs), `raw/meta/metadata.csv`,
  `frames/<video>/frame_XXXXXX.PNG`, `logs/`.
- `galar_bench/taxonomy.py` — EVERY mapping decision (Saurin tiers, repo FindingType/GISegment
  mapping, fine-tuned reachability). Change decisions here only.
- `galar_bench/data/` — `galar_labels.py` (load + normalise one video), `galar_fetch.py` +
  `httpfile.py` (stream ONE video's frames out of a remote solid 7z via HTTP range requests).
- `galar_bench/groundtruth/` — `events.py` (lesion events), `dataset_stats.py` (all GT numbers),
  `gt_report.py` (deterministic GT report in endostudio template).
- `galar_bench/pipeline/` — DB-free mirror of endostudio stages: `imaging.py` (verbatim copy), `prompts.py`
  (verbatim text; finding_type enum parameterised: `--vocab repo|galar`), `vlm.py` (repo request shape;
  Online + OpenAI Batch backends, audit to responses.jsonl, token/cost accounting), `stages.py` (stage logic +
  `DEVIATIONS` list), `run.py` (resumable orchestrator, `--until`, `--max-rows` for dev, `--blur repo|pNN`).
  `galar_ml.py` = Approach 1b (Galar report fields as options, multi-label per frame, on a source run's kept frames;
  `--prompt v1|names|v2|report`, `--examples`, `--logprobs`). Experiments: `verify.py`, `anatomy_window.py`,
  `findings_window.py`, `anatomy_colour.py` (label-free pylorus from colour change point).
- `galar_bench/eval/` — `lexicon.py` (report text -> Galar reporting categories, negation rule),
  `report_metrics.py` (R1 anatomy, R2 findings, R3 impression, R4 evidence chain, R5 cost).
  `galar_ml_metrics.py` = GT vs GPT numbers for Approach 1b (same event/report code on both; `--post` JSON applies
  `postprocess.py` options, `--tag` writes eval/<tag>/). `experiments.py --spec <json>` = variant comparison table.
- `galar_bench/reports/` — `figures.py`, `dataset_pdf.py` (Galar GT analysis PDF), `figures_eval.py`,
  `eval_pdf.py` (model benchmark PDF; interpretation text comes from a notes JSON).
- `outputs/runs/<run>/` — one pipeline run: frames.json, segments.json, report.json/.md, intermediary/,
  responses.jsonl, profile.json, eval/metrics.json.
- `outputs/` — generated tables (`dataset_stats/`), per-video GT (`gt_structured/`, `gt_reports/`).
- `reports/Galar_GT_dataset_analysis.pdf` — the dataset write-up.
- `../endostudio/` — the original repo (pipeline to mirror: `celery_worker/worker/stages/*`,
  prompts in `celery_worker/worker/vlm/prompts.py`). Do not modify it.

## Commands (use the venv; system Python lacks deps)
```
PY=/c/Users/acer/galar_bench_env/.venv/Scripts/python.exe   # uv venv, Python 3.11
$PY -m galar_bench.groundtruth.dataset_stats      # ~30 s, all 80 videos
$PY -m galar_bench.groundtruth.gt_report          # renders outputs/gt_reports/*.json
$PY -m galar_bench.reports.dataset_pdf            # rebuilds the PDF from outputs/
$PY -m galar_bench.data.galar_fetch --video 21 --out C:/Users/acer/galar_data/frames --log-dir C:/Users/acer/galar_data/logs
$PY -m galar_bench.pipeline.run --video 21 --blur repo --backend batch     # run name: v21_gpt-4.1-mini_galar_blurrepo
$PY -m galar_bench.eval.report_metrics --run <run_name>
$PY -m galar_bench.pipeline.galar_ml --source-run <run>      # then eval.galar_ml_metrics --run <run with _galarml_>
$PY -m galar_bench.reports.galar_ml_pdf --run <galarml run> --compare <repo run> --notes <json> --out reports/<name>.pdf
$PY -m galar_bench.reports.eval_pdf --runs A=<runA> B=<runB> --notes <notes.json> --out reports/<name>.pdf
$PY -m galar_bench.data.galar_fetch --video 1 --out C:/Users/acer/galar_data/frames --max-files 1200 --jpeg-only
$PY -m galar_bench.eval.experiments --spec outputs/benchmarks/exp_test_v21.json --out outputs/benchmarks/exp_test_v21.csv
$PY -m galar_bench.reports.experiments_pdf --notes outputs/benchmarks/experiments_notes.json --out reports/<name>.pdf
bash scripts/smoke_gpt.sh                                                   # waits for frames, runs A+B, evaluates
```
Run from the `galar_bench/` project dir. Install deps: `uv pip install --python $PY <pkg>`.

## Conventions / gotchas
- Gaps and distances are in stored frames (CSV rows), never the `frame` index (PillCam steps by 5,
  Olympus by 1, a few holes). Galar has NO frame rate: no clock time, no FP/hour.
- `section` string is the anatomy source of truth (video 6 row 0 has an all-zero one-hot).
- Technical labels exist only in videos 5, 8, 9, 13, 14, 22; NaN elsewhere means "not annotated".
- Default event gap = 3 (`config.DEFAULT_GAP`); always also report gap 0 and 10.
- Every module logs via `logging_utils.setup_logging` and profiles via `Profiler`.
- Secrets: OpenAI / HF keys go in a gitignored `.env` (never in code, docs or logs).
  The user pasted keys in chat on 2026-11-11; recommend rotation.
- Hardware: laptop has 7.8 GB RAM / 4 GB RTX 3050 — Qwen3-VL-8B cannot run locally. User chose free
  Colab/Kaggle T4 (4-bit NF4 base for both base and LoRA — matches QLoRA training).
- The user asked to be consulted before any substantial amendment to the endostudio pipeline stages.
- gpt-4.1-nano (repo default) is deprecated (404); gpt-4.1-mini is used (same call shape: temperature/seed).
  gpt-5.x models are reasoning models and reject temperature — do not swap in without changing the call shape.
- Repo blur gate (60) drops most capsule frames incl. lesion frames; user approved running both 'repo' and
  label-free 'p10' (drop blurriest 10% per video). Never tune thresholds on GT of the test video: choose on dev
  videos (31, 1), freeze (see outputs/benchmarks/exp_plan_frozen.json), then run test once.
- Windows: eval tags become folder names -> no `|` or `:` (experiments.py sanitises).
- Run long jobs detached (`Start-Process ... -WindowStyle Hidden`) or in the foreground; Claude Code background jobs
  get reaped on low RAM.
