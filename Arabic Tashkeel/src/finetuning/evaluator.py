"""
src/finetuning/evaluator.py
----------------------------
Test-set evaluation for fine-tuned full models.

Runs the saved fine-tuned model on the held-out test set, computes DER and WER
(with and without case endings), and prints a comparison table against the
zero-shot baseline.
"""

import json
import logging
import torch
from pathlib import Path
from typing import Any, Dict

from datasets import Dataset

from src.baseline.inference import run_inference, load_finetuned_model, strip_prefix_echo
from src.baseline.metrics import check_alignment, compute_metrics
from src.config import OUTPUTS_DIR
from src.config import TASK_PREFIX


def evaluate_finetuned_on_test(
    model_dir: Path,
    test_sources: list,
    test_refs: list,
    train_size: int,
    output_dir: Path,
    log: logging.Logger,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Run a fine-tuned model on the test set and compute evaluation metrics.

    Parameters
    ----------
    model_dir : Path
        Directory containing the saved fine-tuned model and tokenizer.
    test_sources : list[str]
        Undiacritized source strings (with task prefix already prepended if needed).
    test_refs : list[str]
        Gold diacritized reference strings.
    train_size : int
        Training size used for this model (for file naming).
    output_dir : Path
        Directory where predictions and metric files are written.
    log : logging.Logger
        Logger instance.
    device : str
        'cuda' or 'cpu'.

    Returns
    -------
    dict
        Metric dict with keys: der_with_ce, der_without_ce, wer_with_ce,
        wer_without_ce, n_examples, n_aligned, tag.
    """
    log.info(f"\n{'=' * 70}")
    log.info(f"Test Set Evaluation: Full FT (train_size={train_size})")
    log.info(f"{'=' * 70}")

    tag = f"full_ft_{train_size}"

    # ── Load model ────────────────────────────────────────────────────────────
    log.info(f"Loading model from {model_dir}...")
    tokenizer, model = load_finetuned_model(model_dir, device)

    # ── Run inference ─────────────────────────────────────────────────────────
    log.info(f"\nRunning inference on {len(test_sources)} test examples...")
    predictions = run_inference(
        test_sources,
        model,
        tokenizer,
        batch_size=16,
        max_src_len=256,
        max_tgt_len=256,
        device=device,
        desc=f"Test inference (size={train_size})",
    )

    # Defensive post-processing: strip any exact TASK_PREFIX echoes from
    # the beginning of predicted strings (addresses the "Prefix Echo" bug).
    if TASK_PREFIX:
        predictions = [strip_prefix_echo(p) for p in predictions]

    # Save raw predictions
    preds_path = output_dir / f"full_ft_test_preds_{train_size}.txt"
    preds_path.write_text("\n".join(predictions), encoding="utf-8")
    log.info(f"✓ Predictions saved: {preds_path}")

    # ── Check alignment ───────────────────────────────────────────────────────
    log.info("\nChecking alignment...")
    aligned_refs, aligned_preds, hallucinations = check_alignment(
        test_refs,
        predictions,
        tag=tag,
        output_dir=output_dir,
        log=log,
    )

    # ── Compute metrics ───────────────────────────────────────────────────────
    log.info("\nComputing test metrics...")
    metrics = compute_metrics(
        test_refs,
        predictions,
        tag=tag,
        output_dir=output_dir,
        log=log,
    )

    # Save a copy of metrics inside the model directory for easy reference
    test_results_path = model_dir / f"test_results_{train_size}.json"
    with open(test_results_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"✓ Test results saved: {test_results_path}")

    # ── Free GPU memory before next model ─────────────────────────────────────
    # BUG FIX: torch.cuda.empty_cache() throws on CPU-only environments.
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def create_test_comparison_table(
    baseline_metrics: dict,
    full_ft_metrics: dict,
    output_dir: Path,
    log: logging.Logger,
) -> None:
    """
    Save and log a formatted comparison table: Baseline vs Full FT sizes.

    Parameters
    ----------
    baseline_metrics : dict
        Output of compute_metrics for the zero-shot baseline.
        Expected keys: der_with_ce, der_without_ce, wer_with_ce, wer_without_ce.
    full_ft_metrics : dict
        Nested dict keyed by train_size string ("5000", "20000", "80000"),
        each value being the output of evaluate_finetuned_on_test.
    output_dir : Path
        Where to write full_ft_test_comparison.json.
    log : logging.Logger
        Logger instance.
    """
    log.info("\n" + "=" * 70)
    log.info("TEST SET COMPARISON: Baseline vs Full FT")
    log.info("=" * 70)

    comparison = {
        "baseline":      baseline_metrics,
        "full_ft_5000":  full_ft_metrics.get("5000",  {}),
        "full_ft_20000": full_ft_metrics.get("20000", {}),
        "full_ft_80000": full_ft_metrics.get("80000", {}),
    }

    comp_path = output_dir / "full_ft_test_comparison.json"
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    log.info(f"✓ Comparison saved: {comp_path}")

    log.info("\n  │ Model            │ DER w/ CE │ DER w/o CE │ WER w/ CE │ WER w/o CE │")
    log.info(  "  ├──────────────────┼───────────┼────────────┼───────────┼────────────┤")

    b = baseline_metrics
    log.info(
        f"  │ Baseline (0-shot) │  {b['der_with_ce']:.4f}   │   {b['der_without_ce']:.4f}    │  "
        f"{b['wer_with_ce']:.4f}   │   {b['wer_without_ce']:.4f}    │"
    )

    for size in [5000, 20000, 80000]:
        key = str(size)
        if key not in full_ft_metrics:
            continue

        ft = full_ft_metrics[key]
        # Guard against zero baseline (avoids ZeroDivisionError)
        b_der = max(b["der_with_ce"],    1e-9)
        b_wer = max(b["wer_with_ce"],    1e-9)
        b_der_nce = max(b["der_without_ce"], 1e-9)
        b_wer_nce = max(b["wer_without_ce"], 1e-9)

        der_impr     = (b_der     - ft["der_with_ce"])    / b_der     * 100
        wer_impr     = (b_wer     - ft["wer_with_ce"])    / b_wer     * 100
        der_impr_nce = (b_der_nce - ft["der_without_ce"]) / b_der_nce * 100
        wer_impr_nce = (b_wer_nce - ft["wer_without_ce"]) / b_wer_nce * 100

        log.info(
            f"  │ Full FT ({size:>5}) │  {ft['der_with_ce']:.4f}   │   {ft['der_without_ce']:.4f}    │  "
            f"{ft['wer_with_ce']:.4f}   │   {ft['wer_without_ce']:.4f}    │"
        )
        log.info(
            f"  │ ↳ Improvement    │ {der_impr:>+7.1f}%  │ {der_impr_nce:>+8.1f}%   │ "
            f"{wer_impr:>+7.1f}%  │ {wer_impr_nce:>+8.1f}%   │"
        )

    log.info("  └──────────────────┴───────────┴────────────┴───────────┴────────────┘\n")