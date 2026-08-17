#!/usr/bin/env python3
"""
Stage 3: Comprehensive LoRA Rank & Data Scale Ablation Study
============================================================
Fine-tunes AraT5v2-base-1024 across specified LoRA ranks (r=8, r=16) and
dataset sizes (5k, 20k, Full). Performs evaluation via the official project
inference pipeline to generate alignment files and diagnostic tables.

Prerequisites:
  python stage_00_prepare_data.py
  python stage_01_baseline.py

Usage:
  python stage_03_lora_complete_ablation.py --ranks 8 16 --sizes 5000 20000 full

"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset

# ── Official framework imports ────────────────────────────────────────────────
from src.config import (
    MODEL_NAME,
    OUTPUTS_DIR,
    SEED,
    TASK_PREFIX,
    MAX_SRC_LEN,   # 512 — defined in config, not redefined here
    MAX_TGT_LEN,   # 512
)
from src.utils.logger import setup_logger
from src.utils.system import get_gpu_stats

# run_inference already calls strip_prefix_echo internally on every batch;
# importing it here is for documentation / type-check purposes only.
# Do NOT call strip_prefix_echo again on the returned predictions.
from src.baseline.inference import run_inference

from src.baseline.metrics import check_alignment, compute_metrics

# ── Reproducibility ───────────────────────────────────────────────────────────
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Training hyper-parameters ─────────────────────────────────────────────────
LR         = 5e-4
BATCH_SIZE = 16
GRAD_ACCUM = 2   # effective batch = 16 × 2 = 32

# Issue 1 Fix: single global constant — identical for all rank cells.
# Varying target_modules between ranks confounded rank vs architecture effects.
TARGET_MODULES = ["q", "v"]

# Issue 2 Fix: named constant so epoch count has one authoritative source.
NUM_EPOCHS = 3


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 5: Integrated LoRA Rank & Data Scale Ablation Suite"
    )
    parser.add_argument(
        "--ranks", type=int, nargs="+", default=[8, 16],
        help="LoRA ranks to benchmark",
    )
    parser.add_argument(
        "--sizes", type=str, nargs="+", default=["5000", "20000", "full"],
        help="Dataset slices (integers or 'full')",
    )
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    log = setup_logger(OUTPUTS_DIR / "stage_05_ablation.log")

    log.info("=" * 80)
    log.info("STAGE 5: INTEGRATED LoRA RANK & DATA SCALE ABLATION SUITE")
    log.info(f"Base Model      : {MODEL_NAME}")
    log.info(f"Target Ranks    : {args.ranks}")
    log.info(f"Data Slices     : {args.sizes}")
    log.info(f"Device          : {DEVICE}")
    log.info(f"TARGET_MODULES  : {TARGET_MODULES}  (constant across all cells)")
    log.info(f"NUM_EPOCHS      : {NUM_EPOCHS}")
    log.info(f"MAX_SRC_LEN     : {MAX_SRC_LEN}")
    log.info(f"MAX_TGT_LEN     : {MAX_TGT_LEN}")
    log.info("=" * 80)

    if hasattr(sys.modules[__name__], "get_gpu_stats"):
        get_gpu_stats(log)

    # ── Load Baseline Benchmark ───────────────────────────────────────────────
    baseline_path = OUTPUTS_DIR / "baseline_metrics.json"
    if not baseline_path.exists():
        log.error("baseline_metrics.json not found. Run stage_01_baseline.py first.")
        sys.exit(1)

    with open(baseline_path) as f:
        base_metrics = json.load(f)
    b = {
        "der_w":  base_metrics["DER_with_case_ending"],
        "der_wo": base_metrics["DER_without_case_ending"],
        "wer_w":  base_metrics["WER_with_case_ending"],
        "wer_wo": base_metrics["WER_without_case_ending"],
    }

    # ── Load Held-out Test Set ────────────────────────────────────────────────
    refs_path    = OUTPUTS_DIR / "refs.txt"
    sources_path = OUTPUTS_DIR / "sources.txt"
    if not refs_path.exists() or not sources_path.exists():
        log.error("refs.txt or sources.txt missing from outputs/. Run stage_01 first.")
        sys.exit(1)

    with open(refs_path, encoding="utf-8") as f:
        test_refs = [line.strip() for line in f if line.strip()]
    with open(sources_path, encoding="utf-8") as f:
        test_sources_raw = [line.strip() for line in f if line.strip()]

    # Caller is responsible for prepending TASK_PREFIX (inference.py contract)
    test_sources = [TASK_PREFIX + s for s in test_sources_raw]

    # ── Load Training Splits ──────────────────────────────────────────────────
    log.info("\nLoading workspace splits from disk...")
    train_ds_master = Dataset.load_from_disk(str(OUTPUTS_DIR / "train_ds"))
    val_ds          = Dataset.load_from_disk(str(OUTPUTS_DIR / "val_ds"))
    log.info(f"  train_ds_master : {len(train_ds_master):,} examples")
    log.info(f"  val_ds          : {len(val_ds):,} examples")

    # ── HuggingFace imports (deferred to avoid slow import on CLI --help) ─────
    from transformers import (
        AutoTokenizer,
        AutoModelForSeq2SeqLM,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )
    from peft import LoraConfig, TaskType, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_fn(batch):
        """Prepend task prefix and tokenize source/target pairs."""
        prefixed = [TASK_PREFIX + s for s in batch["source"]]
        return tokenizer(
            prefixed,
            text_target=batch["target"],
            max_length=MAX_SRC_LEN,
            truncation=True,
            padding=False,
        )

    # Tokenise the validation split once — shared across all ablation cells
    val_tok = val_ds.map(
        tokenize_fn,
        batched=True,
        remove_columns=val_ds.column_names,
        desc="Tokenizing val split",
    )

    # ── Master performance tracking matrix ────────────────────────────────────
    master_summary: dict = {}

    # ── Double Ablation Loop ──────────────────────────────────────────────────
    for rank in args.ranks:

        # Issue 1 Fix: alpha = 2 × r for consistent LoRA scaling.
        # Issue 1 Fix: target_modules is the global constant for EVERY rank.
        #   Previously ["q","v"] for r=8 and ["q","k","v","o"] for r=16 —
        #   this confounded rank differences with architecture differences.
        alpha          = rank * 2
        target_modules = TARGET_MODULES  # ["q", "v"] — never changes

        for size_str in args.sizes:
            size_lbl = size_str.lower()
            exp_tag  = f"lora_r{rank}_{size_lbl}"
            n_train  = len(train_ds_master)

            # ── Slice the training set ────────────────────────────────────────
            if size_lbl == "full":
                train_sub = train_ds_master
                size_val  = n_train
            else:
                size_val = int(size_str)
                if size_val > n_train:
                    log.warning(
                        f"Requested slice {size_val:,} > available {n_train:,}; skipping."
                    )
                    continue
                rng       = np.random.default_rng(SEED)
                idx       = sorted(
                    rng.choice(n_train, size=size_val, replace=False).tolist()
                )
                train_sub = train_ds_master.select(idx)

            log.info(
                f"\n{'─'*80}\n"
                f"Experiment : rank={rank}  alpha={alpha}  "
                f"target_modules={target_modules}  data={size_lbl} ({size_val:,})\n"
                f"{'─'*80}"
            )

            trial_dir = OUTPUTS_DIR / f"{exp_tag}_results"
            trial_dir.mkdir(parents=True, exist_ok=True)

            train_tok = train_sub.map(
                tokenize_fn,
                batched=True,
                remove_columns=train_sub.column_names,
                desc=f"Tokenizing train_{size_lbl}",
            )

            # ── Issue 2 Fix: per-slice warmup_steps ──────────────────────────
            # warmup_ratio cannot provide proportional warmup across slices of
            # different sizes because it is applied as a fixed percentage of
            # total_steps regardless of how many steps that actually is.
            # For a 5 k slice vs the full 80 k slice the step counts differ by
            # 16×; warmup_ratio gives the same schedule shape but wildly
            # different absolute warm-up durations relative to each slice.
            # Explicit warmup_steps = 10 % of total_steps guarantees the
            # learning rate reaches its peak at the same *relative* position
            # in every cell's training curve.
            #
            # total_steps = ceil(size_val / effective_batch) × NUM_EPOCHS
            effective_batch = BATCH_SIZE * GRAD_ACCUM          # 32
            steps_per_epoch = math.ceil(size_val / effective_batch)
            total_steps     = steps_per_epoch * NUM_EPOCHS
            warmup_steps    = max(1, round(0.10 * total_steps))

            log.info(
                f"  LR schedule : steps/epoch={steps_per_epoch}  "
                f"total={total_steps}  warmup={warmup_steps} (10 %)"
            )

            # ── Model initialisation ──────────────────────────────────────────
            base_model = AutoModelForSeq2SeqLM.from_pretrained(
                MODEL_NAME, low_cpu_mem_usage=True
            ).to(DEVICE)

            lora_cfg = LoraConfig(
                r=rank,
                lora_alpha=alpha,              # 2 × r — consistent scaling
                target_modules=target_modules, # ["q", "v"] — constant
                lora_dropout=0.05,
                bias="none",
                task_type=TaskType.SEQ_2_SEQ_LM,
            )
            model = get_peft_model(base_model, lora_cfg)
            model.print_trainable_parameters()

            ckpt_path = OUTPUTS_DIR / f"ckpt_{exp_tag}"

            # Issue 2 Fix: epoch-based strategies + explicit per-slice warmup.
            # warmup_ratio removed; warmup_steps is set dynamically above.
            training_args = Seq2SeqTrainingArguments(
                output_dir=str(ckpt_path),
                # ── batch / gradient ─────────────────────────────────────────
                per_device_train_batch_size=BATCH_SIZE,
                per_device_eval_batch_size=BATCH_SIZE,
                gradient_accumulation_steps=GRAD_ACCUM,
                # ── optimiser ────────────────────────────────────────────────
                learning_rate=LR,
                weight_decay=0.01,
                lr_scheduler_type="cosine",
                warmup_steps=warmup_steps,     # Issue 2 Fix: slice-proportional
                # ── epochs & evaluation ───────────────────────────────────────
                num_train_epochs=NUM_EPOCHS,   # global constant, not a magic number
                evaluation_strategy="epoch",   # Issue 2 Fix: epoch-based
                save_strategy="epoch",         # Issue 2 Fix: epoch-based
                logging_strategy="epoch",      # Issue 2 Fix: epoch-based
                # ── checkpointing ─────────────────────────────────────────────
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                save_total_limit=10,
                # ── hardware ──────────────────────────────────────────────────
                bf16=True,
                dataloader_num_workers=0,
                # ── misc ──────────────────────────────────────────────────────
                seed=SEED,
                remove_unused_columns=False,
                predict_with_generate=False,   # we run inference manually
                report_to="none",
            )

            trainer = Seq2SeqTrainer(
                model=model,
                args=training_args,
                data_collator=DataCollatorForSeq2Seq(
                    tokenizer=tokenizer,
                    model=model,
                    padding=True,
                    pad_to_multiple_of=8,
                    label_pad_token_id=-100,
                ),
                train_dataset=train_tok,
                eval_dataset=val_tok,
                tokenizer=tokenizer,
            )

            # ── Train ─────────────────────────────────────────────────────────
            t0            = time.time()
            train_result  = trainer.train()
            runtime_min   = (time.time() - t0) / 60
            eval_loss     = trainer.evaluate().get("eval_loss", float("inf"))

            # Persist adapter weights
            trainer.save_model(str(trial_dir / "adapter_checkpoint"))

            # ── Inference ────────────────────────────────────────────────────
            # Issue 3 Fix: run_inference already calls strip_prefix_echo on
            # every decoded batch internally (src/baseline/inference.py line:
            #   decoded = [strip_prefix_echo(d) for d in decoded]
            # ).  Do NOT call it again here — a double-strip would corrupt any
            # prediction whose legitimate content matches PREFIX_ECHO_PATTERN.
            log.info("Running formal evaluation via framework inference pipeline...")
            predictions = run_inference(
                test_sources,
                model,
                tokenizer,
                # batch_size=BATCH_SIZE,
                batch_size=128,
                max_src_len=MAX_SRC_LEN,   # 512 from src.config
                max_tgt_len=MAX_TGT_LEN,   # 512 from src.config
                device=DEVICE,
                desc=f"Inference {exp_tag}",
            )
            # predictions are already prefix-echo-free at this point.

            # ── Save predictions ──────────────────────────────────────────────
            preds_file = OUTPUTS_DIR / f"{exp_tag}_test_preds.txt"
            preds_file.write_text("\n".join(predictions), encoding="utf-8")
            log.info(f"  Predictions saved → {preds_file}")

            # ── Alignment (skeleton-aware, NFC-normalised) ────────────────────
            # check_alignment writes:
            #   {tag}_der_refs.txt, {tag}_der_preds.txt, {tag}_hallucinations.json
            # compute_metrics calls check_alignment internally, so we call it
            # here only if we need the hallucination log as a separate artefact.
            # Passing the same refs/preds to both is safe because check_alignment
            # is deterministic and idempotent for the same inputs.
            aligned_refs, aligned_preds, hallucinations = check_alignment(
                test_refs, predictions,
                tag=exp_tag,
                output_dir=OUTPUTS_DIR,
                log=log,
            )

            # ── Metrics (NFC + skeleton-aware DER from metrics.py) ────────────
            # Issue 3 Fix: compute_metrics uses the corrected metrics.py
            # (NFC normalisation via normalize_arabic_text + difflib skeleton
            # alignment in compute_der fallback + aligned WER denominator).
            metrics = compute_metrics(
                test_refs, predictions,
                tag=exp_tag,
                output_dir=OUTPUTS_DIR,
                log=log,
            )

            # ── Aggregate run summary ─────────────────────────────────────────
            run_summary = {
                "rank":           rank,
                "alpha":          alpha,
                "target_modules": target_modules,
                "train_size":     size_val,
                "train_loss":     round(train_result.training_loss, 5),
                "eval_loss":      round(eval_loss, 5),
                "runtime_min":    round(runtime_min, 2),
                "warmup_steps":   warmup_steps,
                "total_steps":    total_steps,
                "der_with_ce":    metrics["der_with_ce"],
                "der_without_ce": metrics["der_without_ce"],
                "wer_with_ce":    metrics["wer_with_ce"],
                "wer_without_ce": metrics["wer_without_ce"],
                "n_aligned":      metrics["n_aligned"],
                "alignment_rate": metrics["alignment_rate"],
            }
            master_summary[exp_tag] = run_summary

            with open(trial_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
                json.dump(run_summary, f, indent=2, ensure_ascii=False)

            # ── Memory management ─────────────────────────────────────────────
            del base_model, model, trainer
            torch.cuda.empty_cache()
            shutil.rmtree(ckpt_path, ignore_errors=True)

    # ── Save master matrix ────────────────────────────────────────────────────
    master_path = OUTPUTS_DIR / "lora_ablation_master_matrix.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2, ensure_ascii=False)
    log.info(f"\n✓ Master matrix saved → {master_path}")

    # ── Final comparison table ────────────────────────────────────────────────
    def gain(base: float, target: float) -> float:
        """Relative improvement over base (positive = better)."""
        return (base - target) / max(abs(base), 1e-9) * 100

    log.info("\n" + "=" * 100)
    log.info("FINAL TEST SET COMPARISON: Zero-Shot Baseline vs Multi-Rank LoRA Slices")
    log.info("=" * 100)
    log.info(
        "  │ Model Configuration              │ DER w/ CE │ DER w/o CE │"
        " WER w/ CE │ WER w/o CE │"
    )
    log.info(
        "  ├──────────────────────────────────┼───────────┼────────────┼"
        "───────────┼────────────┤"
    )
    log.info(
        f"  │ Zero-Shot Baseline               │  {b['der_w']:.4f}   │"
        f"   {b['der_wo']:.4f}    │  {b['wer_w']:.4f}   │   {b['wer_wo']:.4f}    │"
    )

    for key, r in master_summary.items():
        lbl = f"r={r['rank']:<2} | {key.split('_')[2]:>5} examples"
        log.info(
            "  ├──────────────────────────────────┼───────────┼────────────┼"
            "───────────┼────────────┤"
        )
        log.info(
            f"  │ LoRA {lbl:<27} │  {r['der_with_ce']:.4f}   │"
            f"   {r['der_without_ce']:.4f}    │  {r['wer_with_ce']:.4f}   │"
            f"   {r['wer_without_ce']:.4f}    │"
        )
        log.info(
            f"  │  ↳ Δ vs baseline                  │"
            f" {gain(b['der_w'],  r['der_with_ce']):>+7.1f}%  │"
            f" {gain(b['der_wo'], r['der_without_ce']):>+8.1f}%   │"
            f" {gain(b['wer_w'],  r['wer_with_ce']):>+7.1f}%  │"
            f" {gain(b['wer_wo'], r['wer_without_ce']):>+8.1f}%   │"
        )

    log.info(
        "  └──────────────────────────────────┴───────────┴────────────┴"
        "───────────┴────────────┘\n"
    )


if __name__ == "__main__":
    main()