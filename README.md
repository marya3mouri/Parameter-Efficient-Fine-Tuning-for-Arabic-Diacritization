# Arabic Text Diacritization (Tashkeel) — AraT5v2 Fine-Tuning Pipeline

Automatic restoration of Arabic short vowel marks (harakat) using fine-tuned AraT5v2-base-1024,
with full-parameter and LoRA ablation experiments on a GCP A100 cluster.

---

## Project Overview

Arabic text is frequently written without diacritics (harakat), which mark short vowels and
distinguish words that share the same consonant skeleton but carry different meanings and
pronunciations. Restoring these marks automatically is a core challenge in Arabic NLP,
affecting downstream tasks such as text-to-speech, machine translation, and morphological analysis.

This project frames diacritization as a **sequence-to-sequence generation task**: a stripped
(skeleton) Arabic sentence is passed to a pre-trained encoder-decoder model with a task prefix
(`تشكيل: `), and the model learns to autoregressively generate the fully diacritized equivalent.

---

## Model

| Property | Value |
|---|---|
| Base model | `UBC-NLP/AraT5v2-base-1024` |
| Architecture | T5 encoder-decoder Transformer |
| Parameters | 367.5M total |
| Pre-training | 70B Arabic tokens |
| Max sequence length | 1,024 tokens |
| Task prefix | `تشكيل: ` |

Two fine-tuning strategies are compared:

**Full fine-tuning** — all 367.5M parameters updated.

**LoRA (Parameter-Efficient Fine-Tuning)** — only low-rank decomposition matrices injected into
the query (`q`) and value (`v`) attention projections are updated. This reduces the trainable
parameter count to 884,736 (r=8, ~0.24%) or 1,769,472 (r=16, ~0.48%), dramatically lowering
memory and compute requirements.

---

## Dataset

| Property | Value |
|---|---|
| Source | `Misraj/Sadeed_Tashkeela` (HuggingFace Hub) |
| Raw size | 1,045,183 examples |
| After filtering | 1,044,519 examples (664 rejected) |
| Train split | 80,000 examples |
| Validation split | 5,000 examples |
| Test split | 5,000 examples (10,068 evaluation sequences) |
| Seed | 42 (fully deterministic) |

Preprocessing highlights:

- Schema validation ensures every (source, target) pair has a valid diacritized target whose
  stripped skeleton exactly matches the source.
- Deduplication operates on (source, target) tuples, not bare source strings, preserving valid
  Arabic homographs (e.g., كَتَبَ vs كُتِبَ).
- All text is NFC-normalized before any metric computation to eliminate Unicode byte-sequence
  ambiguity in combining diacritics.

---

## Evaluation Metrics

**DER (Diacritic Error Rate)** — primary metric. Counts mismatched diacritic sequences over
aligned base characters. Two variants are reported:

- DER with case endings (i'rab) — full diacritization
- DER without case endings — strips final-position diacritics before comparison

**WER (Word Error Rate)** — secondary metric. Computed on the aligned subset only.

**Skeleton-Aware Alignment** — before computing any metric, predictions are aligned to references
by stripping all diacritics and running a sequence-matcher on the resulting character skeletons.
Only perfectly aligned pairs are passed to the DER library; mismatches are logged separately.
This prevents single hallucinated characters from cascading into inflated error counts.

---

## Key Results

### Full Fine-Tuning (Stage 02)

| Train Size | Train Loss | Eval Loss | WER w/ CE | WER w/o CE |
|---|---|---|---|---|
| 5,000 | — | — | — | — |
| 20,000 | — | — | — | — |
| 80,000 | 0.906 | 0.384 | ~17.4% | — |

The 80k full fine-tuned model reduced WER from a ~98% zero-shot baseline to ~17.4% — an 82%
relative improvement.

### LoRA Ablation (Stage 03)

| Model | DER w/ CE | DER w/o CE | WER w/ CE | WER w/o CE | Alignment |
|---|---|---|---|---|---|
| Zero-Shot Baseline | 0.6173 | 0.5830 | 1.0103 | 1.0103 | 6.9% |
| LoRA r=8, 5k | 1.3622 | 1.3622 | 1.2811 | 1.2351 | 1.5% |
| LoRA r=8, 20k | 0.9872 | 0.9872 | 0.9761 | 0.9396 | 5.8% |
| LoRA r=8, 80k | 0.4773 | 0.4773 | 0.5656 | 0.5336 | 28.9% |
| LoRA r=16, 5k | 1.3367 | 1.3367 | 1.1883 | 1.1510 | 4.0% |
| LoRA r=16, 20k | 0.8553 | 0.8553 | 0.8937 | 0.8565 | 7.3% |
| **LoRA r=16, 80k** | **0.2577** | **0.2577** | **0.3404** | **0.3120** | **55.3%** |

**Core findings:**

1. **Data scale dominates rank.** Going from 5k to 80k training examples drops DER by ~3× for
   both ranks. The 5k and 20k LoRA models perform worse than the zero-shot baseline, confirming
   that LoRA requires sufficient data to overcome the task-adaptation gap before it becomes
   competitive.

2. **Rank matters at scale.** r=16 consistently outperforms r=8, but the gap is only practically
   meaningful at full data. LoRA r=16 full achieves DER=0.2577 vs r=8 full at 0.4773 — a 46%
   relative improvement from doubling the rank.

3. **Best model: LoRA r=16, 80k** — DER=0.2577, WER=0.3404, beating the zero-shot baseline by
   58% on DER and 66% on WER, while updating only 0.48% of total parameters.

4. **Metric limitation note:** DER with and without case endings are identical across all LoRA
   models. This is a known artefact of the Levenshtein fallback triggered when the primary DER
   library encounters non-standard haraqat sequences in model predictions. The baseline correctly
   shows a difference (0.6173 vs 0.5830), confirming the issue is specific to LoRA outputs.
   Results should be interpreted with this caveat.

---

## Pipeline Stages

```
stage_00_prepare_data.py      Download, filter, split, validate dataset
stage_01_baseline.py          Zero-shot inference + DER/WER baseline
stage_02_full_finetune.py     Full-parameter fine-tuning (5k / 20k / 80k)
stage_03_lora_complete_ablation.py   LoRA r=8 and r=16 across all data sizes
```

Each stage writes all outputs to `outputs/` (a symlink into `experiments/<TRIAL>/outputs/`).
Stages are independent — each can be rerun without affecting the others.

---

## Repository Structure

```
arabic-diacritization-Tashkeel/
├── src/
│   ├── config.py                   Global constants (MODEL_NAME, SEED, TASK_PREFIX, ...)
│   ├── baseline/
│   │   ├── inference.py            Batched seq2seq inference with EOS-aware generation
│   │   └── metrics.py              DER / WER / skeleton-aware alignment
│   ├── data/
│   │   ├── loader.py               HuggingFace dataset download + merge
│   │   ├── preprocessor.py         Filtering, renaming, NFC normalization
│   │   ├── splitter.py             Deterministic train/val/test splits
│   │   ├── validator.py            Post-split quality checks
│   │   └── card.py                 DATA_CARD.md generator
│   ├── finetuning/
│   │   ├── full_ft.py              Full-parameter Seq2SeqTrainer wrapper
│   │   ├── data_loader.py          Split loader for fine-tuning stages
│   │   └── evaluator.py            Test-set evaluation for fine-tuned models
│   └── utils/
│       ├── logger.py               Timestamped logger setup
│       └── system.py               GPU stats helper
├── experiments/                    One subdirectory per trial (auto-created)
├── outputs -> experiments/TRIAL/outputs/   Symlink to active trial outputs
├── stage_00_prepare_data.py
├── stage_01_baseline.py
├── stage_02_full_finetune.py
├── stage_03_lora_complete_ablation.py
└── README.md
```

---

## Setup and Running

### Prerequisites

- GCP VM with NVIDIA A100 GPU (tested on A100-SXM4-80GB)
- Python 3.12, CUDA-enabled PyTorch
- SSH key at `C:\Users\HITECH\.ssh\my-gcp-key` (Windows local machine)
- HuggingFace account with access to `Misraj/Sadeed_Tashkeela`

### One-Time SSH Config (local machine)

Add to `~/.ssh/config` on your local machine to avoid typing the key path every time:

```
Host gcp-cluster
    HostName 34.158.93.211
    User Marya_Amouri
    IdentityFile ~/.ssh/my-gcp-key
```

After this, all SSH and SCP commands can use `gcp-cluster` as the host.

### Connecting to the VM

```bash
# From local Git Bash
ssh -i "C:\Users\HITECH\.ssh\my-gcp-key" Marya_Amouri@34.158.93.211

# Or if SSH config is set up
ssh gcp-cluster
```

### Environment Setup (on VM, first time only)

```bash
# Activate virtual environment
source ~/venvs/myenv/bin/activate

# Install dependencies
pip install transformers peft datasets accelerate torch --break-system-packages

# Login to HuggingFace (required for dataset access)
hf auth login
# Then visit https://huggingface.co/datasets/Misraj/Sadeed_Tashkeela and accept the license
```

### Running the Pipeline (on VM)

```bash
cd ~/arabic-diacritization-Tashkeel
source ~/venvs/myenv/bin/activate

# Stage 0 — data preparation (run once)
python stage_00_prepare_data.py --trial TRIAL_v1

# Stage 1 — zero-shot baseline
python stage_01_baseline.py

# Stage 2 — full fine-tuning (all three sizes)
python stage_02_full_finetune.py

# Stage 2 — evaluation only (models already trained)
python stage_02_full_finetune.py --test-only

# Stage 3 — LoRA ablation (all ranks and sizes)
python stage_03_lora_complete_ablation.py --ranks 8 16 --sizes 5000 20000 full

# Stage 3 — specific ranks/sizes only
python stage_03_lora_complete_ablation.py --ranks 16 --sizes 20000 full
```

For long runs, use `nohup` to protect against SSH disconnection:

```bash
nohup python stage_03_lora_complete_ablation.py --ranks 8 16 --sizes 5000 20000 full \
    > outputs/stage_03_nohup.log 2>&1 &

# Monitor progress
tail -f outputs/stage_05_ablation.log
```

### Uploading Files to VM

```bash
# From local Git Bash — upload a single file
scp -i ~/.ssh/my-gcp-key src/baseline/inference.py \
    Marya_Amouri@34.158.93.211:~/arabic-diacritization-Tashkeel/src/baseline/inference.py

# Upload multiple files
scp -i ~/.ssh/my-gcp-key file1.py file2.py \
    Marya_Amouri@34.158.93.211:~/arabic-diacritization-Tashkeel/

# With SSH config shortcut
scp src/baseline/inference.py gcp-cluster:~/arabic-diacritization-Tashkeel/src/baseline/inference.py
```

### Downloading Results to Local Machine

```bash
# From local Git Bash — download full outputs folder
scp -i ~/.ssh/my-gcp-key -r \
    Marya_Amouri@34.158.93.211:~/arabic-diacritization-Tashkeel/outputs/ \
    /d/programs-data/PyCharm/Arabic_Tashkeel/outputs/

# Download key result files only
scp -i ~/.ssh/my-gcp-key \
    Marya_Amouri@34.158.93.211:~/arabic-diacritization-Tashkeel/outputs/lora_ablation_master_matrix.json \
    Marya_Amouri@34.158.93.211:~/arabic-diacritization-Tashkeel/outputs/baseline_metrics.json \
    Marya_Amouri@34.158.93.211:~/arabic-diacritization-Tashkeel/outputs/full_ft_test_comparison.json \
    /d/programs-data/PyCharm/Arabic_Tashkeel/outputs/

# With SSH config shortcut
scp -r gcp-cluster:~/arabic-diacritization-Tashkeel/outputs/ \
    /d/programs-data/PyCharm/Arabic_Tashkeel/outputs/
```

---

## Output Files Reference

After a complete pipeline run, `outputs/` contains:

```
outputs/
├── DATA_CARD.md                        Dataset statistics and split summary
├── sources.txt                         Test set — undiacritized inputs (10,068 lines)
├── refs.txt                            Test set — diacritized references (10,068 lines)
├── baseline_metrics.json               Zero-shot DER / WER
├── baseline_preds.txt                  Zero-shot predictions
├── full_ft_test_comparison.json        Full fine-tuning test results (all sizes)
├── full_ft_results_{5000,20000,80000}/ Saved model checkpoints
├── lora_ablation_master_matrix.json    All LoRA ablation metrics in one file
├── lora_r{8,16}_{5000,20000,full}_results/   LoRA adapter checkpoints
├── lora_r{8,16}_{5000,20000,full}_test_preds.txt
├── lora_r{8,16}_{5000,20000,full}_metrics.json
└── stage_0{0,1,2}_ablation.log        Full run logs
```

---

## Hardware

All experiments were run on a single **NVIDIA A100-SXM4-80GB** GPU on Google Cloud Platform.
LoRA training uses `bf16` mixed precision. Full fine-tuning uses standard fp32.
Jobs must be run sequentially — parallel GPU use causes OOM errors.

Approximate runtimes per stage on A100:

| Stage | Duration |
|---|---|
| Stage 0 (data prep) | ~6 min |
| Stage 1 (baseline inference) | ~4 min |
| Stage 2 (full FT, all 3 sizes) | ~3–4 hours |
| Stage 3 (LoRA, 6 cells) | ~4–5 hours |