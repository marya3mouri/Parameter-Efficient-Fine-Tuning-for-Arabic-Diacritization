"""
src/finetuning/full_ft.py
--------------------------
Full-parameter fine-tuning of AraT5v2-base-1024 for Arabic diacritization.

Design notes
------------
- All model parameters are trained (no LoRA / parameter-efficient methods).
- Mixed-precision training (fp16) is controlled entirely by the Hugging Face
  Trainer via PyTorch AMP.  The model is loaded in fp32 so the Trainer can
  keep an fp32 master copy for stable gradient accumulation.
- Learning rate is set conservatively (5e-5) with a 5 % linear warmup to
  avoid early divergence on small datasets (5k examples, few gradient steps).
- EarlyStoppingCallback with patience=3 prevents overfitting on small splits.

Hyper-parameters
----------------
  lr                : 5e-5  (was 3e-4 — too aggressive, caused NaN on 5k split)
  warmup_ratio      : 0.05  (5 % of total steps)
  batch (effective) : 16    (8 per device × 2 gradient accumulation steps)
  epochs            : 3 for ≥20k examples, 5 for 5k examples
  fp16              : True  (handled by Trainer/AMP, NOT at model load time)
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def tokenize_dataset(ds, tokenizer, max_length: int = 256):
    """
    Tokenize a HuggingFace Dataset for seq2seq training.

    Parameters
    ----------
    ds : datasets.Dataset
        Must have 'source' (undiacritized) and 'target' (diacritized) columns.
    tokenizer : PreTrainedTokenizer
        AraT5v2 tokenizer.
    max_length : int
        Maximum token length for both source and target (default: 256).

    Returns
    -------
    datasets.Dataset
        Tokenized dataset with 'input_ids', 'attention_mask', 'labels'.
    """
    def tokenize_fn(batch):
        return tokenizer(
            batch["source"],
            text_target=batch["target"],
            max_length=max_length,
            truncation=True,
            padding=False,  # padding done dynamically by DataCollator
        )

    return ds.map(
        tokenize_fn,
        batched=True,
        remove_columns=["source", "target"],
        num_proc=1,  # keep num_proc=1: multi-proc doesn't help for tokenization
        desc="Tokenizing",
    )


def train_full_model(
    train_ds,
    val_ds,
    train_size: int,
    model_name: str = "UBC-NLP/AraT5v2-base-1024",
    output_dir: Path = None,
    log: logging.Logger = None,
    device: str = "cuda",
    num_train_epochs: int = 3,
) -> Dict[str, Any]:
    """
    Fine-tune all parameters of AraT5v2 for diacritization.

    Parameters
    ----------
    train_ds : datasets.Dataset
        Training split (source/target columns).
    val_ds : datasets.Dataset
        Validation split used for early stopping.
    train_size : int
        Number of training examples (used for naming output directories).
    model_name : str
        HuggingFace model identifier.
    output_dir : Path
        Root outputs directory.  Checkpoints go to output_dir/full_ft_ckpt_{train_size},
        best model to output_dir/full_ft_results_{train_size}.
    log : logging.Logger
        Logger instance.
    device : str
        'cuda' or 'cpu'.

    Returns
    -------
    dict
        Training summary: loss, eval loss, steps, runtime, model path.
    """
    log.info("=" * 70)
    log.info(f"Full Model Fine-Tuning (train_size={train_size})")
    log.info("=" * 70)

    ckpt_dir    = output_dir / f"full_ft_ckpt_{train_size}"
    results_dir = output_dir / f"full_ft_results_{train_size}"
    results_dir.mkdir(parents=True, exist_ok=True)

    # ── Tokenise ──────────────────────────────────────────────────────────────
    log.info("\nTokenizing datasets...")
    tokenizer  = AutoTokenizer.from_pretrained(model_name)
    train_tok  = tokenize_dataset(train_ds, tokenizer)
    val_tok    = tokenize_dataset(val_ds, tokenizer)
    log.info(f"  train: {len(train_tok)} | val: {len(val_tok)}")

    # ── Load model ────────────────────────────────────────────────────────────
    log.info("Loading model...")
    # BUG FIX: do NOT pass torch_dtype=torch.float16 here.
    # Loading weights in fp16 conflicts with fp16=True in TrainingArguments,
    # which uses PyTorch AMP and requires an fp32 master copy to avoid NaN gradients.
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        low_cpu_mem_usage=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"  Params: {n_params / 1e6:.1f}M (all trainable, loaded in fp32)")

    # ── Training hyper-parameters ─────────────────────────────────────────────
    # Number of epochs is controlled by the caller to ensure consistency
    # across different dataset sizes (ablation study correctness).
    num_epochs = int(num_train_epochs)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(ckpt_dir),
        # ── Batch & accumulation ──────────────────────────────────────────
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,   # effective batch = 16
        # ── Learning rate & schedule ──────────────────────────────────────
        learning_rate=5e-5,              # BUG FIX: was 3e-4 — too aggressive
        warmup_ratio=0.05,               # BUG FIX: added — prevents early instability
        lr_scheduler_type="linear",
        # ── Epochs & evaluation ───────────────────────────────────────────
        # BUG FIX (Issue 6): Switch to epoch-based evaluation strategy to
        # ensure all dataset sizes are evaluated at identical epoch boundaries,
        # eliminating the confound from step-based evaluation being uneven
        # across ablation sizes (5k→12.8 epochs, 20k→3.2 epochs, 80k→0.8 epochs)
        num_train_epochs=num_epochs,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        # ── Best model selection ──────────────────────────────────────────
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=10,             # keep more checkpoints (one per epoch + best)
        # ── Precision & reproducibility ───────────────────────────────────
        fp16=True,                       # AMP mixed-precision (works with fp32 weights)
        seed=42,
        # ── Logging ───────────────────────────────────────────────────────
        logging_strategy="epoch",        # Log at epoch boundaries
        report_to="none",
        disable_tqdm=False,
        # ── Misc ─────────────────────────────────────────────────────────
        dataloader_num_workers=0,
        remove_unused_columns=False,
        predict_with_generate=False,
        label_smoothing_factor=0.0,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        data_collator=collator,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        tokenizer=tokenizer,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3),
        ],
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    log.info(f"\nTraining (epochs={num_epochs}, eval_steps={eval_steps})...")
    t0           = time.time()
    train_result = trainer.train()
    elapsed      = (time.time() - t0) / 60

    log.info(f"Training complete in {elapsed:.1f} min")

    # ── Final eval ────────────────────────────────────────────────────────────
    log.info("Final evaluation...")
    final_eval = trainer.evaluate()

    # ── Save model ────────────────────────────────────────────────────────────
    log.info(f"Saving model to {results_dir}...")
    trainer.save_model(str(results_dir))
    tokenizer.save_pretrained(str(results_dir))

    # ── Compile results ───────────────────────────────────────────────────────
    results = {
        "method":                  "full_ft",
        "train_size":              train_size,
        "train_examples":          len(train_tok),
        "val_examples":            len(val_tok),
        "num_epochs":              num_epochs,
        "learning_rate":           5e-5,
        "warmup_ratio":            0.05,
        "batch_size":              16,
        "gradient_accumulation":   2,
        "train_loss":              round(train_result.training_loss, 6),
        "final_eval_loss":         round(final_eval["eval_loss"], 6),
        "global_steps":            train_result.global_step,
        "runtime_min":             round(elapsed, 2),
        "model_dir":               str(results_dir),
        "n_parameters_millions":   n_params / 1e6,
    }

    results_path = results_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    log.info(f"\n✓ Results saved: {results_path}")
    log.info(f"  train_loss: {results['train_loss']:.4f}")
    log.info(f"  eval_loss:  {results['final_eval_loss']:.4f}")
    log.info(f"  steps:      {results['global_steps']} in {results['runtime_min']:.1f} min")

    return results