"""
src/baseline/inference.py
"""

import logging
import re
from pathlib import Path
from typing import List

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig

PREFIX_ECHO_PATTERN = re.compile(r'^\s*_?تشكيل:\s*')
ARTIFACT_PATTERN = re.compile(r'(</s>|<pad>|\s)+$')


def strip_prefix_echo(prediction: str) -> str:
    prediction = PREFIX_ECHO_PATTERN.sub('', prediction)
    prediction = ARTIFACT_PATTERN.sub('', prediction)
    return prediction.strip()


def _build_generation_config(tokenizer, max_new_tokens: int) -> GenerationConfig:
    return GenerationConfig(
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        decoder_start_token_id=tokenizer.pad_token_id,
        num_beams=1,
        do_sample=False,
        early_stopping=True,
        no_repeat_ngram_size=3,
        max_new_tokens=max_new_tokens,
    )


def run_inference(
    sources: List[str],
    model,
    tokenizer,
    batch_size: int = 16,
    max_src_len: int = 512,
    max_tgt_len: int = 512,
    device: str = "cuda",
    desc: str = "Inference",
) -> List[str]:
    model.eval()
    predictions: List[str] = []

    with torch.no_grad():
        for i in tqdm(range(0, len(sources), batch_size), desc=desc):
            batch = sources[i : i + batch_size]

            enc = tokenizer(
                batch,
                max_length=max_src_len,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)

            actual_src_len = int(
                (enc["input_ids"] != tokenizer.pad_token_id)
                .sum(dim=1)
                .max()
                .item()
            )
            dynamic_max = min(max_tgt_len, max(1, int(actual_src_len * 1.5)))

            gen_cfg = _build_generation_config(tokenizer, max_new_tokens=dynamic_max)

            gen_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                generation_config=gen_cfg,
            )

            decoded = tokenizer.batch_decode(
                gen_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            decoded = [strip_prefix_echo(d) for d in decoded]
            predictions.extend(decoded)

    return predictions


def load_baseline_model(model_name: str, device: str = "cuda"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    _log_model_info(model_name, model, device)
    return tokenizer, model


def load_finetuned_model(model_dir: Path, device: str = "cuda"):
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(model_dir), low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    _log_model_info(str(model_dir), model, device)
    return tokenizer, model


def _log_model_info(name: str, model, device: str) -> None:
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logging.getLogger("arabic_diac").info(
        f"✓ Loaded model: {name}  ({n_params:.1f}M params) → {device}"
    )
