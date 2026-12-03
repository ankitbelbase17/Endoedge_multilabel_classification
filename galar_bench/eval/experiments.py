"""Experiment table: score (galar_ml run, post-processing) variants with identical code.

    python -m galar_bench.eval.experiments --spec outputs/benchmarks/exp_dev_v31.json --out outputs/benchmarks/exp_dev_v31.csv

Spec: JSON list of {"name", "run", "post" (optional), "extra_runs" (optional: anatomy_window /
verify runs whose cost is added)}. Every variant is written to <run>/eval/exp_<name>/.
"""

from __future__ import annotations

import argparse
import json
import logging
import re

import pandas as pd

from galar_bench import config
from galar_bench.eval.galar_ml_metrics import evaluate


def run_cost(run: str) -> float:
    prof = json.loads((config.OUTPUT_DIR / "runs" / run / "profile.json").read_text())
    return float(prof["counters"].get("cost_usd_total", 0.0))


def table(spec: list[dict]) -> pd.DataFrame:
    rows = []
    for v in spec:
        tag = "exp_" + re.sub(r"[^A-Za-z0-9_.+-]", "_", v["name"])
        out = evaluate(v["run"], v.get("post"), tag, quiet=True)
        h = dict(out["headline"])
        h["cost_usd"] = run_cost(v["run"]) + sum(run_cost(r) for r in v.get("extra_runs", []))
        tiers = out["tiers"]
        rows.append({"variant": v["name"], **h,
                     "P2_found": f"{tiers['P2']['detected']}/{tiers['P2']['gt_events']}",
                     "P2_gpt_episodes": tiers["P2"]["gpt_episodes"],
                     "study_labels_gpt": ", ".join(out["study"]["any_frame"]["gpt"]),
                     "study_labels_gt": ", ".join(out["study"]["any_frame"]["gt"])})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logging.disable(logging.INFO)
    df = table(json.loads(open(a.spec).read()))
    df.to_csv(a.out, index=False)
    cols = ["variant", "events_found_right_label", "gt_events", "gpt_episodes", "gpt_episodes_matching",
            "event_f1", "flagged_frames", "gt_abnormal_frames", "any_sens", "any_spec", "any_ppv",
            "study_precision", "study_recall", "anatomy_acc", "cost_usd"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
