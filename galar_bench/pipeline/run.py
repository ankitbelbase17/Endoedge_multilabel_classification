"""Run the endostudio-mirror pipeline on one Galar video with one model.

    python -m galar_bench.pipeline.run --video 21 --model gpt-4.1-mini --backend batch
    python -m galar_bench.pipeline.run --video 21 --until preprocess      # no API calls

Output: outputs/runs/<run_name>/
    run_state.json   stage checkpoint (resumable)     frames.json   per-frame state (all stages)
    segments.json    landmark runs                    report.json   sections + impression + recommendation
    report.md        human-readable report            intermediary/ cited frames (JPEG) + manifest
    responses.jsonl  raw model outputs (no images)    profile.json  timings, calls, tokens, cost
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

from dotenv import load_dotenv

from galar_bench import config
from galar_bench.data.galar_labels import load_video
from galar_bench.logging_utils import Profiler, setup_logging
from galar_bench.pipeline import prompts as P
from galar_bench.pipeline import stages as S
from galar_bench.pipeline.vlm import OnlineBackend, VlmSettings, make_backend

log = logging.getLogger("run")
STAGES = ["extract", "preprocess", "segment", "analyse", "report", "summary"]


def frame_index(video: int, max_rows: int | None = None) -> list[tuple[int, int, Path]]:
    df = load_video(video)
    if max_rows:  # dev/testing only: first N stored frames
        df = df[df["row"] < max_rows]
    root = config.FRAMES_DIR / str(video)
    jroot = config.DATA_ROOT / "jpeg" / str(video)  # extract() reads the JPEG cache first
    out, missing = [], 0
    for row, frame in zip(df["row"], df["frame"], strict=True):
        png = root / f"frame_{int(frame):06d}.PNG"
        if png.exists() or (jroot / f"{int(frame):06d}.jpg").exists():
            out.append((int(row), int(frame), png))
        else:
            missing += 1
    if missing:
        raise SystemExit(f"video {video}: {missing} labelled frames missing on disk; finish galar_fetch first")
    return out


class Run:
    def __init__(self, args):
        self.args = args
        self.dir = config.OUTPUT_DIR / "runs" / args.run_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "run_state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"done": []}
        self.prof = Profiler()
        prev = self.dir / "profile.json"
        if prev.exists():  # keep counters across resumed invocations
            old = json.loads(prev.read_text())
            for k, v in old.get("counters", {}).items():
                self.prof.count(k, v)
            for k, v in old.get("timings", {}).items():
                self.prof.time_value(k, v["total_s"])
        self.settings = VlmSettings(model=args.model)
        self.vocab = P.VOCABS[args.vocab]
        self.frames: list[dict] = (json.loads((self.dir / "frames.json").read_text())
                                   if (self.dir / "frames.json").exists() else [])

    def save(self, stage: str, extra: dict | None = None) -> None:
        (self.dir / "frames.json").write_text(json.dumps(self.frames))
        if stage not in self.state["done"]:
            self.state["done"].append(stage)
        self.state.setdefault("stage_info", {})[stage] = extra or {}
        self.state["config"] = {"video": self.args.video, "model": self.args.model, "backend": self.args.backend,
                                "analysis_backend": self.args.analysis_backend or self.args.backend,
                                "vocab": self.args.vocab, "max_rows": self.args.max_rows, "blur": self.args.blur,
                                "deviations": S.DEVIATIONS}
        self.state_path.write_text(json.dumps(self.state, indent=1))
        self.prof.dump(self.dir / "profile.json")
        log.info("stage %s done %s", stage, extra or "")

    def kept(self) -> list[dict]:
        return S.kept(self.frames)

    def execute(self) -> None:
        backend = make_backend(self.args.backend, self.settings, self.prof)
        online = OnlineBackend(self.settings, self.prof)
        for stage in STAGES:
            if stage in self.state["done"]:
                continue
            if self.args.until and STAGES.index(stage) > STAGES.index(self.args.until):
                log.info("stopping before %s (--until %s)", stage, self.args.until)
                return
            with self.prof.time(f"stage_{stage}"):
                getattr(self, f"_{stage}")(backend, online)

    # -- stages -------------------------------------------------------------
    def _extract(self, backend, online):
        idx = frame_index(self.args.video, self.args.max_rows)
        self.frames = S.extract(idx, config.DATA_ROOT / "jpeg" / str(self.args.video))
        self.save("extract", {"frames": len(self.frames)})

    def _preprocess(self, backend, online):
        self.save("preprocess", S.preprocess(self.frames, self.args.blur))

    def _segment(self, backend, online):
        kept = self.kept()
        idx, reqs = S.segmentation_requests(kept)
        answers = backend.run(reqs, self.dir, "segment")
        failed = [r for r in reqs if not answers[r.custom_id].ok]
        if failed:  # retry once online before failing the stage like the repo would
            log.warning("segment: retrying %d failed anchors online", len(failed))
            answers.update(online.run(failed, self.dir, "segment_retry"))
        segments = S.apply_segmentation(kept, idx, answers)
        (self.dir / "segments.json").write_text(json.dumps(segments, indent=1))
        self.save("segment", {"anchors": len(idx), "segments": len(segments)})

    def _analyse(self, backend, online):
        kept = self.kept()
        if self.args.analysis_backend:
            backend = make_backend(self.args.analysis_backend, self.settings, self.prof)
        answers = backend.run(S.analysis_requests(kept, self.vocab), self.dir, "analyse")
        self.save("analyse", S.apply_analysis(kept, answers, self.vocab))

    def _report(self, backend, online):
        grouped, reqs = S.report_requests(self.kept())
        answers = online.run(reqs, self.dir, "report") if reqs else {}
        sections = S.apply_report(grouped, answers)
        (self.dir / "report_sections.json").write_text(json.dumps(sections, indent=1))
        flagged = {lm: len(v) for lm, v in S.group(self.kept()).items()}
        self.save("report", {"sections": len(sections), "flagged_per_landmark": flagged,
                             "observations_used": {lm: len(v) for lm, v in grouped.items()}})

    def _summary(self, backend, online):
        sections = json.loads((self.dir / "report_sections.json").read_text())
        req = S.summary_request(sections)
        if req is None:
            impression, recommendation = P.NO_FINDINGS_IMPRESSION, P.NO_FINDINGS_RECOMMENDATION
        else:
            res = online.run([req], self.dir, "summary")["summary"]
            if not res.ok:
                raise RuntimeError(f"summary failed: {res.error}")
            impression, recommendation = res.data["impression"].strip(), res.data["recommendation"].strip()
        report = {"video": self.args.video, "model": self.args.model, "sections": sections,
                  "impression": impression, "recommendation": recommendation}
        (self.dir / "report.json").write_text(json.dumps(report, indent=1))
        self._write_markdown(report)
        self._intermediary(report)
        self.save("summary", {"impression_chars": len(impression)})

    # -- artifacts -----------------------------------------------------------
    def _write_markdown(self, report: dict) -> None:
        lines = [f"# Capsule endoscopy report — Galar video {report['video']} ({report['model']})", "", "## Findings"]
        for s in report["sections"]:
            lines.append(f"### {s['landmark'].replace('_', ' ').title()}")
            for ln in s["lines"]:
                cites = ", ".join(f"frame {c['galar_frame']}" for c in ln["citations"])
                lines.append(f"- {ln['text']}  _(cites: {cites or 'none'})_")
        if not report["sections"]:
            lines.append("No mucosal abnormality was identified.")
        lines += ["", "## Impression", report["impression"], "", "## Recommendation", report["recommendation"]]
        (self.dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    def _intermediary(self, report: dict) -> None:
        out = self.dir / "intermediary"
        out.mkdir(exist_ok=True)
        by_order = {f["order"]: f for f in self.frames}
        manifest = []
        for s in report["sections"]:
            for ln in s["lines"]:
                for order in ln["cited_orders"]:
                    f = by_order[order]
                    dst = out / f"{s['landmark']}_{f['galar_frame']:06d}.jpg"
                    shutil.copyfile(f["jpeg"], dst)
                    manifest.append({"file": dst.name, "landmark": s["landmark"], "galar_frame": f["galar_frame"],
                                     "finding_type": f.get("finding_type"), "label": f.get("label"),
                                     "description": f.get("description"), "confidence": f.get("confidence")})
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=int, default=config.SMOKE_VIDEO)
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--backend", choices=["batch", "online"], default="batch")
    ap.add_argument("--vocab", choices=list(P.VOCABS), default="galar")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--until", choices=STAGES, default=None)
    ap.add_argument("--blur", default="repo", help="'repo' (threshold 60) or pNN (drop blurriest NN%% per video)")
    ap.add_argument("--max-rows", type=int, default=None, help="dev only: use the first N stored frames")
    ap.add_argument("--analysis-backend", choices=["batch", "online"], default=None,
                    help="override backend for the analyse stage only")
    args = ap.parse_args()
    args.run_name = args.run_name or f"v{args.video}_{args.model}_{args.vocab}_blur{args.blur}"
    load_dotenv(config.PROJECT_ROOT / ".env")
    run = Run(args)
    setup_logging(run.dir, name="run")
    log.info("run %s: %s", args.run_name, vars(args))
    t0 = time.perf_counter()
    run.execute()
    run.prof.dump(run.dir / "profile.json")
    log.info("finished in %.1f s; cost so far $%.4f", time.perf_counter() - t0,
             run.prof.counters.get("cost_usd_total", 0.0))


if __name__ == "__main__":
    main()
