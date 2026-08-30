#!/usr/bin/env python3
"""
Endo_edge -- build the dataloaders and write an inspection log.

Loads every split, audits it against the target schema, builds the Qwen3-VL
collator, pulls real batches and records exactly what goes into the model and
what comes back out of the label mask. Everything is written to one log file
under logs/ and echoed to stdout.

This is the acceptance check for the data path. It touches no model weights --
only the processor -- so it runs on a login node in a couple of minutes.

    python3 scripts/10_check_dataloader.py
    python3 scripts/10_check_dataloader.py --config configs/data.yaml
    python3 scripts/10_check_dataloader.py --splits train --batches 4 --num-workers 0
"""

from __future__ import annotations

import argparse
import collections
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import torch                                                    # noqa: E402

from endoedge import Config, QwenVLCollator                     # noqa: E402
from endoedge import records as records_mod                     # noqa: E402
from endoedge import sampling, schema                           # noqa: E402
from endoedge.collate import IGNORE_INDEX, InferenceCollator    # noqa: E402
from endoedge.dataset import EndoscopyDataset                   # noqa: E402
from endoedge.loader import build_all, build_processor          # noqa: E402
from endoedge.reporting import Reporter, default_log_path, env_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML config; defaults are used if absent")
    p.add_argument("--root", default=None, help="corpus root (overrides config)")
    p.add_argument("--splits", nargs="*", default=None, help="default: train val test")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--batches", type=int, default=3, help="batches to inspect per split")
    p.add_argument("--examples", type=int, default=2, help="samples shown in full per split")
    p.add_argument("--max-pixels", type=int, default=None)
    p.add_argument("--max-records", type=int, default=None, help="debug: truncate each split")
    p.add_argument("--no-balance", action="store_true")
    p.add_argument("--fold-rare", action="store_true",
                   help="collapse the sparsest finding types into one residual class")
    p.add_argument("--bench-batches", type=int, default=20, help="0 disables the throughput run")
    p.add_argument("--log", default=None, help="explicit log path")
    p.add_argument("--quiet", action="store_true", help="write the log without echoing")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config.from_yaml(args.config) if args.config else Config()
    if args.root:
        cfg.data.root = args.root
    if args.max_records is not None:
        cfg.data.max_records = args.max_records
    if args.fold_rare:
        cfg.data.fold_rare_findings = True
    if args.batch_size is not None:
        cfg.loader.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.loader.num_workers = args.num_workers
    if args.max_pixels is not None:
        cfg.processor.max_pixels = args.max_pixels
    if args.no_balance:
        cfg.loader.balance = False
    return cfg


# ---------------------------------------------------------------------------
# report sections
# ---------------------------------------------------------------------------

def report_config(rep: Reporter, cfg: Config, args) -> None:
    rep.section("ENVIRONMENT")
    rep.kv(env_summary())
    rep.section("CONFIG")
    rep.json_block(cfg.to_dict())

    ip_budget = cfg.processor.max_pixels // (16 * 2) ** 2
    rep.section("VISUAL TOKEN BUDGET")
    rep.kv({
        "patch size / merge": "16 / 2  (one visual token = 32x32 px)",
        "min_pixels": f"{cfg.processor.min_pixels}  ->  {cfg.processor.min_pixels // 1024} tokens",
        "max_pixels": f"{cfg.processor.max_pixels}  ->  {ip_budget} tokens",
        "max_length": cfg.processor.max_length,
        "headroom for text": cfg.processor.max_length - ip_budget,
    })


def report_load(rep: Reporter, bundles) -> None:
    rep.section("SPLIT LOADING")
    rows = []
    for name, b in bundles.items():
        r = b.report
        rows.append([name, r.rows_read, r.kept, r.repathed,
                     len(r.missing_images), len(r.schema_problems)])
    rep.table(rows, ["split", "read", "kept", "repathed", "missing", "schema issues"])

    for name, b in bundles.items():
        r = b.report
        if r.missing_images:
            rep.write(f"\n  {name}: {len(r.missing_images)} missing images, first 5:")
            for m in r.missing_images[:5]:
                rep.bullet(m)
        if r.schema_problems:
            rep.write(f"\n  {name}: {len(r.schema_problems)} schema problems, first 5:")
            for img, probs in r.schema_problems[:5]:
                rep.bullet(f"{img}: {'; '.join(probs)}")


def report_composition(rep: Reporter, bundles) -> None:
    rep.section("COMPOSITION BY SOURCE")
    sources = sorted({r.source for b in bundles.values() for r in b.records})
    rows = []
    for name, b in bundles.items():
        c = records_mod.source_counts(b.records)
        rows.append([name] + [c.get(s, 0) for s in sources] + [len(b.records)])
    rep.table(rows, ["split"] + sources + ["total"])

    for key, title in (("task", "SUPERVISION SIGNAL"),
                       ("landmark", "LANDMARK DISTRIBUTION"),
                       ("finding", "FINDING DISTRIBUTION"),
                       ("grade", "GRADE DISTRIBUTION")):
        rep.section(f"{title} (all splits)")
        allrecs = [r for b in bundles.values() for r in b.records]
        rep.counter(records_mod.distribution(allrecs, key))


def report_leakage(rep: Reporter, bundles) -> None:
    rep.section("LEAKAGE CHECKS")
    splits = {n: b.records for n, b in bundles.items()}
    if len(splits) < 2:
        rep.write("  (need at least two splits)")
        return
    rep.write("  patient id overlap (LIMUC is the only source with ids):")
    for (a, b), n in records_mod.patient_overlap(splits).items():
        rep.bullet(f"{a} vs {b}: {n} {'OK' if n == 0 else '<-- LEAK'}")
    rep.write("  image path overlap:")
    for (a, b), n in records_mod.image_overlap(splits).items():
        rep.bullet(f"{a} vs {b}: {n} {'OK' if n == 0 else '<-- LEAK'}")
    rep.write("")
    rep.write("  Note: GastroVision and HyperKvasir both draw on Baerum Hospital, so")
    rep.write("  near-duplicate frames are expected ACROSS sources. Exact-path checks")
    rep.write("  cannot see those; run a perceptual-hash pass before reporting results.")


def report_balancing(rep: Reporter, cfg: Config, bundles) -> None:
    if "train" not in bundles:
        return
    b = bundles["train"]
    rep.section("CLASS BALANCING (train)")
    if not b.balanced:
        rep.write("  balancing disabled -- natural distribution, shuffle only")
        return
    counts = collections.Counter(sampling.group_of(b.records, cfg.loader.balance_key))
    expected = sampling.expected_counts(
        b.records, cfg.loader.balance_key, cfg.loader.balance_alpha,
        cfg.loader.samples_per_epoch)
    rep.kv({"key": cfg.loader.balance_key,
            "alpha": f"{cfg.loader.balance_alpha}  (0 = natural, 1 = uniform)",
            "samples per epoch": cfg.loader.samples_per_epoch or len(b.records),
            "replacement": cfg.loader.replacement})
    rep.write("")
    total = sum(counts.values())
    rows = []
    for g, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        e = expected.get(g, 0.0)
        rows.append([g, n, f"{100.0 * n / total:5.2f}%", f"{e:8.1f}",
                     f"{100.0 * e / total:5.2f}%", f"{e / n:5.2f}x"])
    rep.table(rows, ["class", "n", "natural", "balanced n", "balanced", "lift"])


def show_example(rep: Reporter, sample, idx: int) -> None:
    rec = sample["record"]
    im = sample["image"]
    rep.write("")
    rep.write(f"  --- example {idx} " + "-" * 55)
    rep.kv({"image": rec.image,
            "source": rec.source,
            "orig_class": rec.orig_class,
            "patient": rec.patient,
            "PIL size / mode": f"{im.size} {im.mode}" if im is not None else "not loaded",
            "group": rec.group}, width=18)
    rep.write("")
    rep.write("  INPUT  (prompt, what the model is conditioned on):")
    rep.code_block(sample["text_prompt"])
    rep.write("")
    rep.write("  OUTPUT (target, the only span the loss sees):")
    rep.code_block(rec.answer)
    rep.write("")
    rep.write("  parsed target:")
    rep.json_block(rec.target)


def report_batch(rep: Reporter, batch, processor, n_examples: int) -> None:
    meta = batch[QwenVLCollator.META_KEY]
    stats = meta["stats"]
    tok = processor.tokenizer

    rep.write("")
    rep.write("  tensors handed to the model:")
    rows = []
    for k, v in QwenVLCollator.strip_meta(batch).items():
        rows.append([k, tuple(v.shape), str(v.dtype),
                     f"{v.numel() * v.element_size() / 1e6:.2f} MB"])
    rep.table(rows, ["key", "shape", "dtype", "size"])

    rep.write("")
    rep.kv({"batch size": stats.batch_size,
            "padded seq len": stats.seq_len,
            "unpadded lens": stats.unpadded_lens,
            "visual tokens": stats.visual_tokens,
            "response tokens": stats.response_tokens,
            "skipped (overflow)": stats.skipped}, width=22)

    labels = batch["labels"]
    supervised = int((labels != IGNORE_INDEX).sum())
    total = labels.numel()
    rep.write("")
    rep.kv({"label positions total": total,
            "supervised (not -100)": f"{supervised}  ({100.0 * supervised / total:.1f}%)",
            "masked": total - supervised}, width=22)

    for i in range(min(n_examples, stats.batch_size)):
        rec = meta["records"][i]
        ids = batch["input_ids"][i]
        lab = labels[i]
        keep = lab != IGNORE_INDEX
        rep.write("")
        rep.write(f"  --- row {i}: {os.path.basename(rec.image)} ({rec.source})")
        rep.write(f"    input_ids[:12]      {ids[:12].tolist()}")
        rep.write(f"    first 12 as tokens  {tok.convert_ids_to_tokens(ids[:12].tolist())}")
        nz = torch.nonzero(keep).flatten()
        rep.write(f"    supervised span     [{int(nz[0])}, {int(nz[-1])}]  "
                  f"({int(keep.sum())} tokens of {int(batch['attention_mask'][i].sum())})")
        rep.write(f"    labels round-trip   {tok.decode(ids[keep], skip_special_tokens=False)!r}")
        rep.write(f"    target JSON         {rec.answer!r}")
        ok = tok.decode(ids[keep], skip_special_tokens=True).strip() == rec.answer.strip()
        rep.write(f"    masking exact       {'YES' if ok else 'NO  <-- MISALIGNED'}")


def report_inference_batch(rep: Reporter, records, processor, cfg: Config) -> None:
    rep.section("INFERENCE BATCH (prompt only, left-padded)")
    ds = EndoscopyDataset(records[:4], processor)
    coll = InferenceCollator(processor, max_length=cfg.processor.max_length,
                             on_overflow=cfg.processor.on_overflow)
    batch = coll([ds[i] for i in range(len(ds))])
    rows = [[k, tuple(v.shape), str(v.dtype)]
            for k, v in QwenVLCollator.strip_meta(batch).items() if torch.is_tensor(v)]
    rep.table(rows, ["key", "shape", "dtype"])
    meta = batch[QwenVLCollator.META_KEY]
    rep.write("")
    rep.write("  no `labels` key -- generation only. Targets kept in meta for scoring:")
    for t, r in zip(meta["targets"][:2], meta["records"][:2]):
        rep.bullet(f"{os.path.basename(r.image)}  ->  {t}")
    # Restore right padding: the two collators share one tokenizer object.
    processor.tokenizer.padding_side = "right"


def report_throughput(rep: Reporter, loader, n_batches: int, cfg: Config) -> None:
    if n_batches <= 0:
        return
    lc = cfg.loader
    # Workers pre-fill num_workers * prefetch_factor batches before the first
    # next() returns. Timing fewer than that just measures how fast a queue
    # drains, which flatters the number by an order of magnitude. Drain the
    # buffer first, then time steady state.
    depth = lc.num_workers * (lc.prefetch_factor or 1) if lc.num_workers > 0 else 0
    warmup = depth + 1
    timed = max(n_batches, depth * 2 or n_batches)

    rep.section(f"THROUGHPUT ({timed} batches, data path only, no model)")
    rep.kv({"prefetch depth": f"{depth} batches "
                              f"({lc.num_workers} workers x {lc.prefetch_factor})",
            "warmup batches": warmup})

    it = iter(loader)
    for _ in range(warmup):
        try:
            next(it)
        except StopIteration:
            break

    t0 = time.perf_counter()
    seen = imgs = 0
    for _ in range(timed):
        try:
            b = next(it)
        except StopIteration:
            break
        seen += 1
        imgs += b["input_ids"].shape[0]
    dt = time.perf_counter() - t0
    rep.write("")
    rep.kv({"batches": seen,
            "images": imgs,
            "wall clock": f"{dt:.2f} s",
            "images / s": f"{imgs / dt:.1f}",
            "s / batch": f"{dt / max(1, seen):.3f}"})
    rep.write("")
    rep.write("  Steady state, post-warmup. Decode plus patch embedding only --")
    rep.write("  no forward or backward pass. Compare against the model step time")
    rep.write("  to see whether the data path is anywhere near the bottleneck.")


# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    cfg = build_config(args)

    log_path = pathlib.Path(args.log) if args.log else default_log_path(
        cfg.dir_for_logs(), "dataloader_check")

    with Reporter(log_path, echo=not args.quiet,
                  title="Endo_edge -- dataloader inspection") as rep:
        report_config(rep, cfg, args)

        rep.section("BUILDING PROCESSOR")
        t0 = time.perf_counter()
        processor = build_processor(cfg.processor)
        rep.kv({"model_id": cfg.processor.model_id,
                "processor": type(processor).__name__,
                "image processor": type(processor.image_processor).__name__,
                "tokenizer": type(processor.tokenizer).__name__,
                "vocab size": len(processor.tokenizer),
                "image token": f"{processor.image_token!r} "
                               f"(id {processor.image_token_id})",
                "pad / eos": f"{processor.tokenizer.pad_token_id} / "
                             f"{processor.tokenizer.eos_token_id}",
                "size": processor.image_processor.size,
                "load time": f"{time.perf_counter() - t0:.2f} s"})

        rep.section("LOADING SPLITS")
        t0 = time.perf_counter()
        _, bundles = build_all(cfg, splits=args.splits, processor=processor, verify=True)
        rep.write(f"  loaded in {time.perf_counter() - t0:.2f} s "
                  f"(label-mask verification is ON for this run)")

        report_load(rep, bundles)
        report_composition(rep, bundles)
        report_leakage(rep, bundles)
        report_balancing(rep, cfg, bundles)

        for name, b in bundles.items():
            rep.section(f"SAMPLES -- {name} (raw dataset items, pre-collation)")
            for i in range(min(args.examples, len(b.dataset))):
                show_example(rep, b.dataset[i], i)

            rep.section(f"BATCHES -- {name} (collated, model-ready)")
            it = iter(b.loader)
            for bi in range(args.batches):
                try:
                    batch = next(it)
                except StopIteration:
                    break
                rep.write("")
                rep.write(f"  ===== batch {bi} " + "=" * 52)
                report_batch(rep, batch, processor, n_examples=args.examples)
            del it

        first = next(iter(bundles.values()))
        report_inference_batch(rep, first.records, processor, cfg)

        if "train" in bundles:
            report_throughput(rep, bundles["train"].loader, args.bench_batches, cfg)

        rep.section("RESULT")
        problems = sum(len(b.report.schema_problems) for b in bundles.values())
        missing = sum(len(b.report.missing_images) for b in bundles.values())
        ok = problems == 0 and missing == 0
        rep.kv({"schema problems": problems,
                "missing images": missing,
                "label masking": "verified exact on every batch pulled",
                "status": "PASS" if ok else "CHECK THE WARNINGS ABOVE"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
