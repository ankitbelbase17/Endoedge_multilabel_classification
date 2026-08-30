#!/usr/bin/env python3
"""Endo_edge v2 supervised fine-tuning: full-FT / LoRA / QLoRA.

Launched by scripts/harness.py, one run at a time, under torchrun. Everything
resumable lives in the checkpoint directory; the harness only records which run
is active and how far it got.

  torchrun --nproc_per_node=2 scripts/train_v2.py --config configs/train_v2.yaml --run full_fp16
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import math
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, DistributedSampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from endoedge.dataset_v2 import (BalancedSourceSampler,  # noqa: E402
                                 EndoEdgeDatasetV2, PairedCollator, load_csv)
from endoedge.prompts_v2 import PromptSampler  # noqa: E402

VISION_KEY = "visual"


# --------------------------------------------------------------------------
# distributed helpers
# --------------------------------------------------------------------------
def dist_setup():
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    return rank, world, local


def is_main() -> bool:
    return int(os.environ.get("RANK", 0)) == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def log0(*a):
    if is_main():
        print(*a, flush=True)


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def build_model(cfg: Dict[str, Any], run: Dict[str, Any], local_rank: int):
    from transformers import AutoProcessor, AutoModelForImageTextToText

    model_id = cfg["model_id"]
    mode = run["mode"]
    # Mixed precision fp16 means fp32 MASTER weights with fp16 compute -- FSDP's
    # MixedPrecision does the casting and reduces grads in fp32, which is what
    # GradScaler needs. Loading the weights in fp16 instead gives fp16 grads and
    # GradScaler rejects them ("Attempting to unscale FP16 gradients").
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[run["precision"]]
    if mode == "full" and run["precision"] == "fp16":
        dtype = torch.float32

    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=cfg["min_pixels"], max_pixels=cfg["max_pixels"])

    kw: Dict[str, Any] = {"dtype": dtype}
    if mode == "qlora":
        from transformers import BitsAndBytesConfig
        q = run["quant"]
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=q["load_in_4bit"],
            bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
            bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
            llm_int8_skip_modules=q.get("skip_modules"))
        kw["device_map"] = {"": local_rank}

    model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    model.config.use_cache = False

    if mode in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if mode == "qlora":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=cfg["gradient_checkpointing"])
        lc = run["lora"]
        model = get_peft_model(model, LoraConfig(
            r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"], bias="none",
            task_type="CAUSAL_LM"))
        if is_main():
            model.print_trainable_parameters()

    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    # The vision tower is `model.visual.*` in Qwen3-VL (27 blocks + merger +
    # patch_embed). PEFT freezes everything outside the adapters, so training it
    # means explicitly turning requires_grad back ON after get_peft_model.
    vis_n = vis_p = 0
    for name, p in model.named_parameters():
        if VISION_KEY in name:
            p.requires_grad_(not cfg["freeze_vision_tower"])
            vis_n += 1
            if not cfg["freeze_vision_tower"]:
                vis_p += p.numel()
    if cfg["freeze_vision_tower"]:
        log0(f"  froze {vis_n} vision-tower tensors")
    else:
        log0(f"  TRAINING vision tower: {vis_n} tensors, {vis_p/1e6:.1f}M params")

    if is_main():
        tot = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log0(f"  total trainable: {tot/1e6:.1f}M")
    return model, processor


def wrap_distributed(model, cfg, run, local_rank, world):
    """FSDP for full fine-tuning, DDP for the adapter runs."""
    if world == 1:
        # qlora is already placed by device_map; the others move here.
        return model if run["mode"] == "qlora" else model.cuda(local_rank)

    if run["mode"] == "full":
        from torch.distributed.fsdp import (CPUOffload, FullyShardedDataParallel as FSDP,
                                            MixedPrecision, ShardingStrategy)
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        import functools
        blocks = set()
        for m in model.modules():
            cn = m.__class__.__name__
            if cn.endswith("DecoderLayer") or cn.endswith("Block"):
                blocks.add(type(m))
        dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[run["precision"]]
        return FSDP(
            model,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=functools.partial(
                transformer_auto_wrap_policy, transformer_layer_cls=blocks),
            mixed_precision=MixedPrecision(param_dtype=dt, reduce_dtype=torch.float32,
                                           buffer_dtype=dt),
            cpu_offload=CPUOffload(offload_params=False),
            device_id=local_rank,
            use_orig_params=True,
            limit_all_gathers=True)

    from torch.nn.parallel import DistributedDataParallel as DDP
    if run["mode"] == "lora":
        model = model.cuda(local_rank)
    return DDP(model, device_ids=[local_rank], find_unused_parameters=False,
               gradient_as_bucket_view=True)


def build_optimizer(model, run):
    """Two groups: LoRA adapters at `lr`, the full-rank vision tower much lower.

    The adapters are randomly initialised and need a large LR; the vision tower
    is pretrained and full-rank, so the same LR would wreck it.
    """
    vis, rest = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (vis if VISION_KEY in name else rest).append(p)
    vlr = run.get("vision_lr", run["lr"])
    groups = [{"params": rest, "lr": run["lr"], "name": "adapters"}]
    if vis:
        groups.append({"params": vis, "lr": vlr, "name": "vision"})
    log0(f"  optimizer groups: adapters {sum(p.numel() for p in rest)/1e6:.1f}M "
         f"@ lr={run['lr']}, vision {sum(p.numel() for p in vis)/1e6:.1f}M @ lr={vlr}")
    if run["optimizer"] == "adamw_8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups, betas=(0.9, 0.999), weight_decay=0.0)
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.0)


# --------------------------------------------------------------------------
# running statistics
# --------------------------------------------------------------------------
class LossStats:
    """Exponential moving average plus a windowed variance of the loss."""

    def __init__(self, decay: float = 0.98, window: int = 100):
        self.decay = decay
        self.ema: Optional[float] = None
        self.win = collections.deque(maxlen=window)

    def update(self, x: float) -> Dict[str, float]:
        self.ema = x if self.ema is None else self.decay * self.ema + (1 - self.decay) * x
        self.win.append(x)
        n = len(self.win)
        if n > 1:
            mu = sum(self.win) / n
            var = sum((v - mu) ** 2 for v in self.win) / (n - 1)
        else:
            var = 0.0
        return {"loss_ema": self.ema, "loss_var": var}


# --------------------------------------------------------------------------
# checkpointing
# --------------------------------------------------------------------------
def ckpt_dir(out: str, step: int) -> str:
    return os.path.join(out, f"checkpoint-{step:07d}")


def save_checkpoint(out, step, epoch, model, optim, sched, scaler, run, keep):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    d = ckpt_dir(out, step)
    os.makedirs(d, exist_ok=True)
    msd, osd = get_state_dict(model, optim)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=os.path.join(d, "dcp"))

    if is_main():
        torch.save({"sched": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None},
                   os.path.join(d, "trainer.pt"))
        json.dump({"step": step, "epoch": epoch, "run": run["name"],
                   "time": time.time()},
                  open(os.path.join(d, "meta.json"), "w"), indent=2)
        # adapter export so LoRA/QLoRA weights are usable without the harness
        if run["mode"] in ("lora", "qlora"):
            base = model.module if hasattr(model, "module") else model
            try:
                base.save_pretrained(os.path.join(d, "adapter"))
            except Exception as e:                      # non-fatal
                print(f"  [warn] adapter export failed: {e}", flush=True)
        # rotate: full-FT states are large, keep only the newest `keep`
        cks = sorted(x for x in os.listdir(out) if x.startswith("checkpoint-"))
        for old in cks[:-keep] if keep > 0 else []:
            shutil.rmtree(os.path.join(out, old), ignore_errors=True)
        json.dump({"step": step, "epoch": epoch},
                  open(os.path.join(out, "last.json"), "w"))
    barrier()
    return d


def find_last_checkpoint(out: str) -> Optional[str]:
    if not os.path.isdir(out):
        return None
    cks = sorted(x for x in os.listdir(out) if x.startswith("checkpoint-"))
    for c in reversed(cks):
        if os.path.exists(os.path.join(out, c, "meta.json")):
            return os.path.join(out, c)
    return None


def load_checkpoint(d, model, optim, sched, scaler):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (get_state_dict,
                                                         set_state_dict)
    msd, osd = get_state_dict(model, optim)
    sd = {"model": msd, "optim": osd}
    dcp.load(sd, checkpoint_id=os.path.join(d, "dcp"))
    set_state_dict(model, optim, model_state_dict=sd["model"],
                   optim_state_dict=sd["optim"])
    t = torch.load(os.path.join(d, "trainer.pt"), map_location="cpu",
                   weights_only=False)
    sched.load_state_dict(t["sched"])
    if scaler is not None and t.get("scaler"):
        scaler.load_state_dict(t["scaler"])
    meta = json.load(open(os.path.join(d, "meta.json")))
    return int(meta["step"]), int(meta["epoch"])


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def validate(model, loader, max_batches: int = 20) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = PairedCollator.strip_meta(batch)
        batch = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        out = model(**batch)
        tot += float(out.loss.detach())
        n += 1
    model.train()
    if dist.is_initialized():
        t = torch.tensor([tot, n], device="cuda", dtype=torch.float64)
        dist.all_reduce(t)
        tot, n = t[0].item(), t[1].item()
    return tot / max(n, 1)


@torch.no_grad()
def sample_inferences(model, processor, records, sampler, cfg, step, k=8):
    """Generate predictions on a few validation images for the wandb table."""
    from PIL import Image
    base = model.module if hasattr(model, "module") else model
    base.eval()
    coll = PairedCollator(processor, sampler, cfg["max_length"], train=False)
    coll.set_step(step)
    rows = []
    for i, rec in enumerate(records[:k]):
        with Image.open(rec.image) as im:
            img = im.convert("RGB")
        b = coll([{"record": rec, "image": img, "index": i}])
        meta = b.pop(PairedCollator.META_KEY)
        b = {kk: (v.cuda() if torch.is_tensor(v) else v) for kk, v in b.items()}
        gen = base.generate(**b, max_new_tokens=192, do_sample=False)
        txt = processor.tokenizer.decode(
            gen[0][b["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok = False
        try:
            ok = json.loads(txt) == rec.target
        except Exception:
            pass
        rows.append({"image": rec.image, "source": rec.source,
                     "orig_class": rec.orig_class,
                     "paired": bool(meta["paired"][0]),
                     "prediction": txt, "target": rec.answer, "exact_match": ok})
    base.train()
    return rows


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/train_v2.yaml"))
    ap.add_argument("--run", required=True, help="run name from the config")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = full schedule")
    args = ap.parse_args()

    conf = yaml.safe_load(open(args.config))
    cfg, wb = conf["common"], conf["wandb"]
    run = next(r for r in conf["runs"] if r["name"] == args.run)
    out = os.path.join(ROOT, cfg["out_root"], run["name"])
    os.makedirs(out, exist_ok=True)

    rank, world, local = dist_setup()
    torch.manual_seed(cfg["seed"] + rank)
    log0(f"== run {run['name']} | mode={run['mode']} | world={world} ==")

    # -- data -------------------------------------------------------------
    csv_path = os.path.join(ROOT, cfg["csv"])
    tr_recs = load_csv(csv_path, "train")
    va_recs = load_csv(csv_path, "val")
    log0(f"  train {len(tr_recs)}  val {len(va_recs)}")

    model, processor = build_model(cfg, run, local)
    model = wrap_distributed(model, cfg, run, local, world)
    model.train()

    sampler_prompt = PromptSampler(cfg["paired_ratio"], cfg["seed"])
    coll_tr = PairedCollator(processor, sampler_prompt, cfg["max_length"], train=True)
    coll_va = PairedCollator(processor, sampler_prompt, cfg["max_length"], train=True)

    ds_tr, ds_va = EndoEdgeDatasetV2(tr_recs), EndoEdgeDatasetV2(va_recs)
    micro = run.get("micro_batch_size") or cfg.get("micro_batch_size") \
            or cfg["per_device_batch_size"]
    if cfg["per_device_batch_size"] % micro:
        raise ValueError("per_device_batch_size must be a multiple of micro_batch_size")
    accum = cfg["per_device_batch_size"] // micro
    log0(f"  micro-batch {micro} x accum {accum} = {cfg['per_device_batch_size']}/GPU")

    if cfg.get("balanced_sources") and world == 1:
        samp_tr = BalancedSourceSampler(tr_recs, micro, seed=cfg["seed"])
        import collections as _c
        log0("  balanced sampling over: "
             + ", ".join(f"{k}={v}" for k, v in
                         sorted(_c.Counter(r.source for r in tr_recs).items())))
    elif world > 1:
        samp_tr = DistributedSampler(ds_tr, num_replicas=world, rank=rank,
                                     shuffle=True, seed=cfg["seed"])
    else:
        samp_tr = None
    samp_va = DistributedSampler(ds_va, num_replicas=world, rank=rank,
                                 shuffle=False) if world > 1 else None

    def make_loaders(nw):
        kw = dict(batch_size=micro, num_workers=nw,
                  pin_memory=True, drop_last=True, persistent_workers=bool(nw))
        if nw:
            kw["prefetch_factor"] = cfg["prefetch_factor"]
        return (DataLoader(ds_tr, sampler=samp_tr, shuffle=samp_tr is None,
                           collate_fn=coll_tr, **kw),
                DataLoader(ds_va, sampler=samp_va, shuffle=False,
                           collate_fn=coll_va, **kw))

    # This login node has refused thread creation under load; fall back rather
    # than die, so the harness does not burn an attempt on a transient limit.
    nw = cfg["num_workers"]
    try:
        dl_tr, dl_va = make_loaders(nw)
        _it = iter(dl_tr); next(_it); del _it        # force the workers to spawn
    except (RuntimeError, OSError) as e:
        fb = cfg.get("num_workers_fallback", 8)
        log0(f"  num_workers={nw} failed ({type(e).__name__}); retrying at {fb}")
        nw = fb
        dl_tr, dl_va = make_loaders(nw)
    log0(f"  dataloader workers: {nw}")

    steps_per_epoch = len(dl_tr) // accum
    total_steps = steps_per_epoch * cfg["epochs"]
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    log0(f"  steps/epoch {steps_per_epoch}  total {total_steps}")

    # -- optim ------------------------------------------------------------
    optim = build_optimizer(model, run)
    warmup = max(1, int(total_steps * cfg["warmup_ratio"]))

    def lr_lambda(s):
        if s < warmup:
            return s / warmup
        p = (s - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if run["precision"] == "fp16" else None

    # -- resume -----------------------------------------------------------
    start_step, start_epoch = 0, 0
    last = find_last_checkpoint(out)
    if last:
        start_step, start_epoch = load_checkpoint(last, model, optim, sched, scaler)
        log0(f"  RESUMED from {last} at step {start_step}, epoch {start_epoch}")

    # -- wandb ------------------------------------------------------------
    wandb_run = None
    if is_main():
        import wandb
        wandb_run = wandb.init(
            entity=wb["entity"], project=wb["project"], id=run["wandb_id"],
            name=run["name"], resume="allow",
            config={**cfg, **{k: v for k, v in run.items()},
                    "total_steps": total_steps, "world_size": world,
                    "global_batch": cfg["per_device_batch_size"] * world})
        print(f"WANDB_URL {run['name']} {wandb_run.url}", flush=True)
        json.dump({"name": run["name"], "url": wandb_run.url, "id": run["wandb_id"]},
                  open(os.path.join(out, "wandb.json"), "w"), indent=2)

    stats = LossStats(cfg["loss_ema_decay"], cfg["loss_var_window"])
    step = start_step
    t0 = time.time()

    for epoch in range(start_epoch, cfg["epochs"]):
        if samp_tr is not None and hasattr(samp_tr, "set_epoch"):
            samp_tr.set_epoch(epoch)
        micro_i, acc_loss, meta = 0, 0.0, {}
        for batch in dl_tr:
            if step >= total_steps:
                break
            coll_tr.set_step(step)
            meta = batch.pop(PairedCollator.META_KEY, {})
            batch = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}

            # DDP: only sync gradients on the last micro-batch of the step
            last_micro = (micro_i + 1) == accum
            ctx = model.no_sync() if (not last_micro and hasattr(model, "no_sync")) \
                  else contextlib.nullcontext()
            with ctx:
                loss = model(**batch).loss / accum
                (scaler.scale(loss) if scaler is not None else loss).backward()
            acc_loss += float(loss.detach()) * accum
            del batch
            micro_i += 1
            if not last_micro:
                continue
            micro_i = 0
            if scaler is not None:
                scaler.unscale_(optim)

            if hasattr(model, "clip_grad_norm_"):          # FSDP
                gnorm = model.clip_grad_norm_(cfg["max_grad_norm"])
            else:
                gnorm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg["max_grad_norm"])
            gnorm = float(gnorm)

            if scaler is not None:
                scaler.step(optim)
                scaler.update()
            else:
                optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            step_loss, acc_loss = acc_loss / accum, 0.0

            if is_main() and step % cfg["log_every"] == 0:
                l = step_loss
                s = stats.update(l)
                wandb_run.log({
                    "train/loss": l, "train/grad_norm": gnorm,
                    "train/loss_ema": s["loss_ema"], "train/loss_var": s["loss_var"],
                    "train/lr": sched.get_last_lr()[0], "train/epoch": epoch,
                    "train/paired_frac": meta.get("n_paired", 0) / max(meta.get("batch_size", 1), 1),
                    "train/samples_per_s": (step - start_step) * cfg["per_device_batch_size"]
                                            * world / max(time.time() - t0, 1e-9),
                    "train/accum_steps": accum,
                }, step=step)
                # Console heartbeat: eval_every is far apart, so without this a
                # healthy run looks indistinguishable from a hung one.
                ce = cfg.get("log_console_every", 25)
                if ce and step % ce == 0:
                    el = time.time() - t0
                    rate = (step - start_step) * cfg["per_device_batch_size"] * world / max(el, 1e-9)
                    eta = (total_steps - step) / max((step - start_step) / max(el, 1e-9), 1e-9)
                    log0(f"  step {step}/{total_steps}  loss {l:.4f}  ema {s['loss_ema']:.4f}  "
                         f"gn {gnorm:.2f}  {rate:.1f} samp/s  eta {eta/3600:.1f}h")

            if step % cfg["eval_every"] == 0:
                vl = validate(model, dl_va)
                if is_main():
                    wandb_run.log({"val/loss": vl}, step=step)
                    log0(f"  step {step}  train {step_loss:.4f}  val {vl:.4f}  gn {gnorm:.2f}")

            if step % cfg["infer_every"] == 0:
                rows = sample_inferences(model, processor, va_recs,
                                         sampler_prompt, cfg, step,
                                         cfg["infer_samples"]) if is_main() else None
                if is_main():
                    import wandb
                    tbl = wandb.Table(columns=["image", "source", "orig_class",
                                              "paired", "prediction", "target",
                                              "exact_match"])
                    for r in rows:
                        tbl.add_data(wandb.Image(r["image"]), r["source"],
                                     r["orig_class"], r["paired"], r["prediction"],
                                     r["target"], r["exact_match"])
                    em = sum(r["exact_match"] for r in rows) / max(len(rows), 1)
                    wandb_run.log({"infer/samples": tbl, "infer/exact_match": em},
                                  step=step)

            if step % cfg["save_every"] == 0:
                save_checkpoint(out, step, epoch, model, optim, sched, scaler,
                                run, cfg["keep_last_checkpoints"])
                log0(f"  saved checkpoint at step {step}")
        if step >= total_steps:
            break

    save_checkpoint(out, step, cfg["epochs"], model, optim, sched, scaler, run,
                    cfg["keep_last_checkpoints"])
    if is_main():
        json.dump({"status": "complete", "step": step,
                   "wandb_url": wandb_run.url if wandb_run else None},
                  open(os.path.join(out, "DONE.json"), "w"), indent=2)
        wandb_run.finish()
    log0(f"== {run['name']} complete at step {step} ==")
    barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
