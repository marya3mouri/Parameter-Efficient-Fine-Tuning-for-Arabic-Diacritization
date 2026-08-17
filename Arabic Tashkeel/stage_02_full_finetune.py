#!/usr/bin/env python3
"""
Stage 2: Full Model Fine-Tuning + Test Set Evaluation
======================================================
Fine-tunes AraT5v2-base-1024 on three training-set sizes (5 000, 20 000,
80 000 examples) and evaluates each model on the held-out test set.

Prerequisites
-------------
  stage_00_prepare_data.py   must have run (outputs/ directory must exist)
  stage_01_baseline.py       must have run (baseline_metrics.json must exist)

Outputs (all in outputs/)
--------------------------
  full_ft_results_{5000,20000,80000}/   saved model checkpoints + results.json
  full_ft_ckpt_{size}/                  training checkpoints (cleaned up after)
  full_ft_test_preds_{size}.txt         raw test predictions
  full_ft_{size}_der_refs.txt           alignment-filtered references (for DER)
  full_ft_{size}_der_preds.txt          alignment-filtered predictions (for DER)
  full_ft_{size}_metrics.json           per-size metric dict
  full_ft_comparison.json               training loss summary across sizes
  full_ft_test_comparison.json          test DER/WER comparison table
  stage_02.log                          full run log

Usage
-----
  # Run all three sizes (typical)
  python stage_02_full_finetune.py

  # Run specific sizes only
  python stage_02_full_finetune.py --sizes 5000 20000

  # Skip one size (e.g. already done)
  python stage_02_full_finetune.py --skip-sizes 5000

  # Test-evaluation only (models already trained, re-run metrics)
  python stage_02_full_finetune.py --test-only
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.config import MODEL_NAME, OUTPUTS_DIR, SEED, TASK_PREFIX
from src.finetuning.data_loader import load_splits_by_size, load_test_sources_and_refs
from src.finetuning.evaluator import evaluate_finetuned_on_test
from src.finetuning.full_ft import train_full_model
from src.utils.logger import setup_logger
from src.utils.system import get_gpu_stats

# ── Reproducibility ───────────────────────────────────────────────────────────
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_SIZES = [5_000, 20_000, 80_000]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2: Full Model Fine-Tuning + Test Evaluation"
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=TRAIN_SIZES,
        help="Training set sizes to run (default: 5000 20000 80000)",
    )
    parser.add_argument(
        "--skip-sizes", type=int, nargs="+", default=[],
        help="Skip these sizes, e.g. --skip-sizes 5000",
    )
    parser.add_argument(
        "--test-only", action="store_true",
        help="Skip training; only evaluate existing model checkpoints on the test set",
    )
    args   = parser.parse_args()
    sizes  = [s for s in args.sizes if s not in args.skip_sizes]

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    log = setup_logger(OUTPUTS_DIR / "stage_02.log")

    log.info("=" * 70)
    log.info("STAGE 2: Full Model Fine-Tuning + Test Evaluation")
    log.info(f"  Model       : {MODEL_NAME}")
    log.info(f"  Device      : {DEVICE}")
    log.info(f"  Sizes       : {sizes}")
    log.info(f"  Test-only   : {args.test_only}")
    log.info("=" * 70)

    get_gpu_stats(log)

    # ── Containers for results ────────────────────────────────────────────────
    all_val_results = {
        "experiment": "full_ft_data_ablation",
        "model":      MODEL_NAME,
        "device":     DEVICE,
        "seed":       SEED,
        "timestamp":  time.strftime("%Y-%m-%d %H:%M UTC"),
        "trials":     {},
    }
    all_test_results = {
        "experiment": "full_ft_test_evaluation",
        "model":      MODEL_NAME,
        "device":     DEVICE,
        "seed":       SEED,
        "timestamp":  time.strftime("%Y-%m-%d %H:%M UTC"),
        "trials":     {},
    }

    t_start = time.time()

    try:
        # ── Load baseline metrics ─────────────────────────────────────────────
        log.info("\nLoading baseline metrics from stage_01...")
        baseline_path = OUTPUTS_DIR / "baseline_metrics.json"
        if not baseline_path.exists():
            log.error(
                "baseline_metrics.json not found. "
                "Run stage_01_baseline.py first."
            )
            sys.exit(1)

        with open(baseline_path) as f:
            baseline_metrics = json.load(f)

        # stage_01 writes both key conventions into baseline_metrics.json
        b = {
            "der_with_ce":    baseline_metrics["DER_with_case_ending"],
            "der_without_ce": baseline_metrics["DER_without_case_ending"],
            "wer_with_ce":    baseline_metrics["WER_with_case_ending"],
            "wer_without_ce": baseline_metrics["WER_without_case_ending"],
        }
        log.info(
            f"✓ Baseline — DER(w/ CE): {b['der_with_ce']:.4f}  "
            f"WER(w/ CE): {b['wer_with_ce']:.4f}"
        )

        # ── Load test set ─────────────────────────────────────────────────────
        log.info("\nLoading test set sources and references...")
        test_sources_raw, test_refs = load_test_sources_and_refs(OUTPUTS_DIR, log)

        # Prepend task prefix — same as stage_01 baseline
        test_sources = [TASK_PREFIX + s for s in test_sources_raw]
        log.info(f"Task prefix '{TASK_PREFIX}' prepended to {len(test_sources):,} test sources")

        # ── Training phase ────────────────────────────────────────────────────
        if not args.test_only:
            for train_size in sizes:
                log.info(f"\n{'=' * 70}")
                log.info(f"TRAINING: train_size={train_size:,}")
                log.info(f"{'=' * 70}")

                # BUG FIX: load_splits_by_size now returns (train, val) not
                # (train, val, test) — the test split is unused during training.
                train_ds, val_ds = load_splits_by_size(train_size, OUTPUTS_DIR, log)

                val_results = train_full_model(
                    train_ds=train_ds,
                    val_ds=val_ds,
                    train_size=train_size,
                    model_name=MODEL_NAME,
                    output_dir=OUTPUTS_DIR,
                    log=log,
                    device=DEVICE,
                    num_train_epochs=3,
                )
                all_val_results["trials"][f"train_{train_size}"] = val_results

                log.info(f"\n  Loss: {val_results['train_loss']:.4f} → {val_results['final_eval_loss']:.4f}")
                log.info(f"  Steps: {val_results['global_steps']}  Runtime: {val_results['runtime_min']:.1f} min")

                # Clean up intermediate checkpoints to save disk space
                ckpt_dir = OUTPUTS_DIR / f"full_ft_ckpt_{train_size}"
                if ckpt_dir.exists():
                    log.info(f"  Removing checkpoints: {ckpt_dir}")
                    shutil.rmtree(ckpt_dir, ignore_errors=True)

        else:
            # Load previously saved training results
            for train_size in sizes:
                results_path = OUTPUTS_DIR / f"full_ft_results_{train_size}" / "results.json"
                if results_path.exists():
                    with open(results_path) as f:
                        all_val_results["trials"][f"train_{train_size}"] = json.load(f)
                    log.info(f"  Loaded existing results for size={train_size:,}")
                else:
                    log.warning(f"  No results.json found for size={train_size:,} — skipping")

        # ── Test evaluation phase ─────────────────────────────────────────────
        log.info(f"\n{'=' * 70}")
        log.info("TEST EVALUATION")
        log.info(f"{'=' * 70}")

        for train_size in sizes:
            model_dir = OUTPUTS_DIR / f"full_ft_results_{train_size}"

            if not model_dir.exists():
                log.warning(
                    f"Model directory not found: {model_dir}  "
                    f"(run without --test-only to train first)"
                )
                continue

            log.info(f"\n{'─' * 70}")
            log.info(f"Evaluating train_size={train_size:,} on test set")
            log.info(f"{'─' * 70}")

            test_results = evaluate_finetuned_on_test(
                model_dir=model_dir,
                test_sources=test_sources,
                test_refs=test_refs,
                train_size=train_size,
                output_dir=OUTPUTS_DIR,
                log=log,
                device=DEVICE,
            )
            all_test_results["trials"][str(train_size)] = test_results

        # ── Save comparison files ─────────────────────────────────────────────
        val_comparison_path = OUTPUTS_DIR / "full_ft_comparison.json"
        with open(val_comparison_path, "w") as f:
            json.dump(all_val_results, f, indent=2)
        log.info(f"\n✓ Validation comparison: {val_comparison_path}")

        test_comparison_path = OUTPUTS_DIR / "full_ft_test_comparison.json"
        with open(test_comparison_path, "w") as f:
            json.dump(all_test_results, f, indent=2)
        log.info(f"✓ Test comparison:        {test_comparison_path}")

        # ── Print validation table ────────────────────────────────────────────
        log.info("\n" + "=" * 70)
        log.info("VALIDATION SUMMARY (Training Loss)")
        log.info("=" * 70)
        log.info("\n  │ Train Size │ Train Loss │ Eval Loss │ Steps │ Runtime (min) │")
        log.info(  "  ├────────────┼────────────┼───────────┼───────┼───────────────┤")
        for size in sizes:
            key = f"train_{size}"
            if key in all_val_results["trials"]:
                r = all_val_results["trials"][key]
                log.info(
                    f"  │ {r['train_size']:>10,} │ {r['train_loss']:>10.4f} │ "
                    f"{r['final_eval_loss']:>9.4f} │ {r['global_steps']:>5} │ "
                    f"{r['runtime_min']:>13.1f} │"
                )
        log.info("  └────────────┴────────────┴───────────┴───────┴───────────────┘\n")

        # ── Print test comparison table ───────────────────────────────────────
        log.info("=" * 70)
        log.info("TEST SET COMPARISON: Baseline vs Full FT")
        log.info("=" * 70)
        log.info("\n  │ Model            │ DER w/ CE │ DER w/o CE │ WER w/ CE │ WER w/o CE │")
        log.info(  "  ├──────────────────┼───────────┼────────────┼───────────┼────────────┤")

        # Baseline row
        log.info(
            f"  │ Baseline (0-shot) │  {b['der_with_ce']:.4f}   │   {b['der_without_ce']:.4f}    │  "
            f"{b['wer_with_ce']:.4f}   │   {b['wer_without_ce']:.4f}    │"
        )

        # Fine-tuned rows
        for size in sizes:
            key = str(size)
            if key not in all_test_results["trials"]:
                continue
            ft = all_test_results["trials"][key]

            # BUG FIX: original code guarded only wer_with_ce against zero division,
            # not der_with_ce. Both are now guarded with max(..., 1e-9).
            def pct_impr(base_val, ft_val):
                return (base_val - ft_val) / max(abs(base_val), 1e-9) * 100

            log.info(
                f"  │ Full FT ({size:>5,}) │  {ft['der_with_ce']:.4f}   │   {ft['der_without_ce']:.4f}    │  "
                f"{ft['wer_with_ce']:.4f}   │   {ft['wer_without_ce']:.4f}    │"
            )
            log.info(
                f"  │ ↳ Improvement    │ "
                f"{pct_impr(b['der_with_ce'],    ft['der_with_ce']):>+7.1f}%  │ "
                f"{pct_impr(b['der_without_ce'], ft['der_without_ce']):>+8.1f}%   │ "
                f"{pct_impr(b['wer_with_ce'],    ft['wer_with_ce']):>+7.1f}%  │ "
                f"{pct_impr(b['wer_without_ce'], ft['wer_without_ce']):>+8.1f}%   │"
            )

        log.info("  └──────────────────┴───────────┴────────────┴───────────┴────────────┘\n")

        # ── Final summary ─────────────────────────────────────────────────────
        elapsed = (time.time() - t_start) / 60
        log.info("=" * 70)
        log.info("✓ STAGE 2 COMPLETE")
        log.info("=" * 70)
        log.info(f"Total runtime: {elapsed:.1f} min")
        log.info("\nOutputs:")
        log.info(f"  Validation summary : {val_comparison_path}")
        log.info(f"  Test comparison    : {test_comparison_path}")
        log.info(f"  Models             : full_ft_results_{{5000,20000,80000}}/")
        log.info(f"  Predictions        : full_ft_test_preds_{{5000,20000,80000}}.txt")
        log.info("=" * 70 + "\n")

    except Exception as e:
        log.error(f"✗ FAILED: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()