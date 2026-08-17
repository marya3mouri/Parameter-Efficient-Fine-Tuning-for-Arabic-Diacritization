"""
src/data/splitter.py
--------------------
Deterministic train/val/test split of the filtered dataset.

Shuffles the entire dataset with a fixed seed and carves out
TRAIN_SIZE + VAL_SIZE + TEST_SIZE examples in that order.
"""

import logging
from typing import Any, Tuple

import numpy as np

from src.config import OUTPUTS_DIR, SEED, TEST_SIZE, TRAIN_SIZE, VAL_SIZE, COL_SOURCE, COL_TARGET


def create_splits(
    ds: Any,
    log: logging.Logger,
) -> Tuple[Any, Any, Any]:
    """
    Shuffle *ds* deterministically and split it into train / val / test.

    Parameters
    ----------
    ds : datasets.Dataset
        Fully filtered dataset (source/target columns).
    log : logging.Logger
        Logger instance.

    Returns
    -------
    (train_ds, val_ds, test_ds) : tuple of datasets.Dataset

    Raises
    ------
    ValueError
        If the dataset has fewer rows than TRAIN_SIZE + VAL_SIZE + TEST_SIZE.
    """
    total_needed = TRAIN_SIZE + VAL_SIZE + TEST_SIZE

    if len(ds) < total_needed:
        raise ValueError(
            f"Dataset too small: {len(ds):,} examples available, "
            f"but {total_needed:,} needed "
            f"(train={TRAIN_SIZE:,} + val={VAL_SIZE:,} + test={TEST_SIZE:,})"
        )

    # BUG FIX (Issue 1): Deduplicate on (source, target) tuples to preserve
    # valid homographs (e.g., كتب can mean "books", "he wrote", or "it was written"
    # depending on diacritization). Deduplicating on source alone removes these.
    seen_pairs = set()
    unique_indices = []

    for i in range(len(ds)):
        src = ds[i][COL_SOURCE]
        tgt = ds[i][COL_TARGET]
        pair = (src, tgt)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            unique_indices.append(i)

    if len(unique_indices) < total_needed:
        raise ValueError(
            f"Not enough unique (source, target) pairs: {len(unique_indices):,} < {total_needed:,}"
        )

    # Use stratified random sampling to avoid order-of-appearance bias
    rng = np.random.default_rng(SEED)
    selected_indices = rng.choice(unique_indices, size=total_needed, replace=False)
    selected_indices = rng.permutation(selected_indices)

    # Allocate to splits
    train_idx = selected_indices[:TRAIN_SIZE].tolist()
    val_idx = selected_indices[TRAIN_SIZE : TRAIN_SIZE + VAL_SIZE].tolist()
    test_idx = selected_indices[TRAIN_SIZE + VAL_SIZE : TRAIN_SIZE + VAL_SIZE + TEST_SIZE].tolist()

    train_ds = ds.select(train_idx)
    val_ds = ds.select(val_idx)
    test_ds = ds.select(test_idx)

    log.info(
        f"✓ Splits created — "
        f"train: {len(train_ds):,}  "
        f"val: {len(val_ds):,}  "
        f"test: {len(test_ds):,}"
    )
    return train_ds, val_ds, test_ds


def save_splits(
    train_ds: Any,
    val_ds: Any,
    test_ds: Any,
    log: logging.Logger,
    output_dir=None,
) -> None:
    """
    Persist each split to disk using HuggingFace's Arrow format.

    Parameters
    ----------
    train_ds, val_ds, test_ds : datasets.Dataset
        The three splits from create_splits().
    log : logging.Logger
        Logger instance.
    output_dir : Path, optional
        Directory to write splits into.  Defaults to OUTPUTS_DIR (the symlink
        set up by stage_00).  Passing an explicit path makes this function
        testable without relying on the global symlink.
    """
    out = output_dir if output_dir is not None else OUTPUTS_DIR

    for name, split in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        path = out / f"{name}_ds"
        split.save_to_disk(str(path))
        log.info(f"  ✓ {name:5s} split saved → {path}  ({len(split):,} examples)")