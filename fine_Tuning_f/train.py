#!/usr/bin/env python3
import os
from typing import Dict, Any, List, Tuple

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    default_data_collator,
)
from peft import LoraConfig, get_peft_model


# -----------------------------
# PATHS
# -----------------------------
BASE_MODEL_PATH = "/home/cemilac/Documents/Fine_Tunning/models/Qwen2.5-7B-Instruct-1M"
TRAIN_PATH      = "/home/cemilac/Documents/Fine_Tunning/data/RTCA_QA.jsonl"  # your chat jsonl
OUT_DIR         = "/home/cemilac/Documents/Fine_Tunning/output_adapters/qwen2.5-7b-chat-lora"
os.makedirs(OUT_DIR, exist_ok=True)


# -----------------------------
# TOKENIZATION
# -----------------------------
MAX_LEN = 2048

def fallback_format(messages: List[Dict[str, str]]) -> str:
    # Only used if tokenizer has no chat_template
    s = ""
    for m in messages:
        role = m["role"].upper()
        content = (m.get("content") or "").strip()
        s += f"{role}:\n{content}\n\n"
    return s

def build_full_text_and_prompt_len(example: Dict[str, Any], tokenizer: AutoTokenizer) -> Tuple[str, int]:
    """
    Returns:
      full_text: formatted text including assistant answer
      prompt_len: token length of prompt portion (system+user + assistant header)
    We will mask labels for tokens < prompt_len.
    """
    msgs = example["messages"]
    assert isinstance(msgs, list) and len(msgs) >= 2, "messages must be a list of chat turns"

    # Prompt = all turns except the last assistant content
    prompt_msgs = msgs[:-1]
    # Full = all turns
    full_msgs = msgs

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        # add_generation_prompt=True means it appends the assistant "start"
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_text   = tokenizer.apply_chat_template(full_msgs,   tokenize=False, add_generation_prompt=False)
    else:
        prompt_text = fallback_format(prompt_msgs) + "ASSISTANT:\n"
        full_text   = fallback_format(full_msgs)

    # prompt length in tokens (no truncation here)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    return full_text, len(prompt_ids)

def tokenize_chat_sft(example: Dict[str, Any], tokenizer: AutoTokenizer) -> Dict[str, Any]:
    full_text, prompt_len = build_full_text_and_prompt_len(example, tokenizer)

    enc = tokenizer(
        full_text,
        truncation=True,
        max_length=MAX_LEN,
        padding=False,
        add_special_tokens=False,
    )

    input_ids = enc["input_ids"]
    labels = input_ids.copy()

    # Mask prompt tokens so loss is computed only on assistant answer tokens
    # If truncation chopped the start, be safe:
    mask_upto = min(prompt_len, len(labels))
    labels[:mask_upto] = [-100] * mask_upto

    enc["labels"] = labels
    return enc


# -----------------------------
# MAIN
# -----------------------------
def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    # LoRA config for Qwen 7B
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj","k_proj","v_proj","o_proj",
            "gate_proj","up_proj","down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # Load JSONL (train only)
    ds = load_dataset("json", data_files={"train": TRAIN_PATH})

    # Remove meta if present (Trainer doesn't need it)
    if "meta" in ds["train"].column_names:
        ds["train"] = ds["train"].remove_columns(["meta"])

    # Tokenize
    ds_tok = ds.map(
        lambda x: tokenize_chat_sft(x, tokenizer),
        remove_columns=ds["train"].column_names,
        desc="Tokenizing (chat SFT, mask prompt tokens)"
    )

    args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=3,
        learning_rate=1e-4,
        warmup_ratio=0.03,
        logging_steps=50,
        save_steps=200,
        save_total_limit=5,
        fp16=True,
        optim="adamw_torch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_tok["train"],
        data_collator=default_data_collator,
    )

    trainer.train()

    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print("✅ LoRA adapter saved to:", OUT_DIR)

if __name__ == "__main__":
    main()
