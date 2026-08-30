#!/usr/bin/env python3
"""Chained training harness for the three Endo_edge runs.

Runs full_fp16 -> lora_r32 -> qlora_int4 in order, one at a time, on the GPUs
selected at launch. State lives in runs/harness_state.json:

    {"runs": {"full_fp16": {"status": "running", "step": 3250, "attempts": 2,
                            "wandb_url": "..."}}, ...}

If a run dies for any reason -- OOM, node pressure, a killed process -- the
harness relaunches it. train_v2.py finds its own last checkpoint and resumes,
so `attempts` climbs but `step` never goes backwards. A run is finished when it
writes DONE.json; only then does the next one start.

    python scripts/harness.py --gpus 1,2
    python scripts/harness.py --status
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "runs", "harness_state.json")
KEYFILE = "/users/dthapa/.config/endoedge/wandb_api_key"
MAX_ATTEMPTS = 20


def load_state() -> Dict[str, Any]:
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"runs": {}, "created": time.time()}


def save_state(s: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    tmp = STATE + ".tmp"
    json.dump(s, open(tmp, "w"), indent=2)
    os.replace(tmp, STATE)          # atomic, so a kill mid-write cannot corrupt it


def run_dir(name: str) -> str:
    return os.path.join(ROOT, "runs", name)


def is_done(name: str) -> bool:
    return os.path.exists(os.path.join(run_dir(name), "DONE.json"))


def last_step(name: str) -> int:
    p = os.path.join(run_dir(name), "last.json")
    if os.path.exists(p):
        try:
            return int(json.load(open(p))["step"])
        except Exception:
            return 0
    return 0


def wandb_url(name: str) -> Optional[str]:
    p = os.path.join(run_dir(name), "wandb.json")
    if os.path.exists(p):
        try:
            return json.load(open(p))["url"]
        except Exception:
            return None
    return None


def pick_gpus(n: int) -> str:
    """Choose the n GPUs with the most free memory (the login node is shared)."""
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
         "--format=csv,noheader,nounits"], capture_output=True, text=True)
    free = []
    for line in q.stdout.strip().splitlines():
        i, tot, used = (int(x) for x in line.split(","))
        free.append((tot - used, i))
    free.sort(reverse=True)
    chosen = sorted(i for _, i in free[:n])
    print(f"[harness] free MiB by GPU: {dict((i, f) for f, i in sorted(free, key=lambda x: x[1]))}")
    return ",".join(str(i) for i in chosen)


def launch(run_name: str, gpus: str, config: str, extra: List[str]) -> int:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HOME"] = "/iopsstor/scratch/cscs/dthapa/hf_home"
    env["HF_HUB_DISABLE_XET"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["TRITON_CACHE_DIR"] = "/iopsstor/scratch/cscs/dthapa/tmp/triton_cache"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if os.path.exists(KEYFILE):
        env["WANDB_API_KEY"] = open(KEYFILE).read().strip()
    n = len(gpus.split(","))
    py = "/iopsstor/scratch/cscs/dthapa/envs/endoedge_train/bin/python"
    train = os.path.join(ROOT, "scripts", "train_v2.py")
    args = ["--config", config, "--run", run_name] + extra
    if n == 1:
        # One GPU: run the script directly. torchrun would add an agent process
        # and a rendezvous for no benefit, and this node is thread-constrained.
        env["RANK"] = env["WORLD_SIZE"] = env["LOCAL_RANK"] = "0"
        env["WORLD_SIZE"] = "1"
        cmd = [py, "-u", train] + args
    else:
        cmd = [py, "-u", "-m", "torch.distributed.run", f"--nproc_per_node={n}",
               "--master_port", str(29500 + (abs(hash(run_name)) % 500)),
               "--tee", "3", "--redirects", "3",
               "--log-dir", os.path.join(run_dir(run_name), "torchrun_logs"),
               train] + args
    log = os.path.join(run_dir(run_name), "harness.log")
    os.makedirs(run_dir(run_name), exist_ok=True)
    print(f"[harness] launching {run_name} on GPU {gpus}  (log: {log})")
    with open(log, "a") as lf:
        lf.write(f"\n===== attempt at {time.ctime()} on GPU {gpus} =====\n")
        lf.flush()
        p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                             cwd=ROOT)
        return p.wait()


def status(conf) -> None:
    s = load_state()
    print(f"{'run':<14}{'status':<12}{'step':>8}{'attempts':>10}  wandb")
    for r in conf["runs"]:
        n = r["name"]
        st = s["runs"].get(n, {})
        cur = "complete" if is_done(n) else st.get("status", "pending")
        print(f"{n:<14}{cur:<12}{last_step(n):>8}{st.get('attempts', 0):>10}  "
              f"{wandb_url(n) or '-'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/train_v2.yaml"))
    ap.add_argument("--gpus", default=None,
                    help="comma list, e.g. 1,2; default = the 2 most free")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", default=None, help="run just this one")
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    conf = yaml.safe_load(open(args.config))
    if args.status:
        status(conf)
        return

    gpus = args.gpus or pick_gpus(conf["common"]["gpus"])
    extra = ["--max-steps", str(args.max_steps)] if args.max_steps else []
    names = [r["name"] for r in conf["runs"]]
    if args.only:
        names = [args.only]

    for name in names:
        s = load_state()
        st = s["runs"].setdefault(name, {"status": "pending", "attempts": 0})
        if is_done(name):
            st["status"] = "complete"
            st["wandb_url"] = wandb_url(name)
            save_state(s)
            print(f"[harness] {name}: already complete, skipping")
            continue

        while st["attempts"] < MAX_ATTEMPTS and not is_done(name):
            st["attempts"] += 1
            st["status"] = "running"
            st["step"] = last_step(name)
            st["last_launch"] = time.time()
            save_state(s)
            before = last_step(name)
            rc = launch(name, gpus, args.config, extra)
            s = load_state()
            st = s["runs"][name]
            st["step"] = last_step(name)
            st["last_rc"] = rc
            st["wandb_url"] = wandb_url(name)

            if is_done(name):
                st["status"] = "complete"
                save_state(s)
                print(f"[harness] {name}: COMPLETE at step {st['step']}  "
                      f"{st.get('wandb_url')}")
                break

            st["status"] = "interrupted"
            save_state(s)
            print(f"[harness] {name}: exited rc={rc} at step {st['step']} "
                  f"(was {before}); relaunching, attempt {st['attempts'] + 1}")
            if st["step"] == before and st["attempts"] >= 3:
                # three launches with zero progress -- something is structurally
                # wrong, not transient. Stop rather than spin.
                print(f"[harness] {name}: no progress in 3 attempts, ABORTING")
                st["status"] = "failed"
                save_state(s)
                sys.exit(2)
            time.sleep(20)

        if not is_done(name):
            print(f"[harness] {name}: gave up after {st['attempts']} attempts")
            sys.exit(3)

    print("\n[harness] all runs complete")
    status(conf)


if __name__ == "__main__":
    main()
