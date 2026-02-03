#!/usr/bin/env python3
import os
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ---------------------------------------
# CONFIG
# ---------------------------------------
os.environ["HF_HUB_OFFLINE"] = "1"

BASE = "/home/cemilac/Documents/Fine_Tunning/models/Qwen2.5-7B-Instruct-1M"
LORA_PATH = "/home/cemilac/Documents/Fine_Tunning/output_adapters/final_adapter_r16_exp"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on: {device}")

SYSTEM_PROMPT = (
    "You are an airworthiness compliance assistant for Indian military aviation. "
    "Answer strictly and only based on the provided regulatory content in EVIDENCE/CONTEXT. "
    "If the answer is not available in the provided content, say exactly: "
    "\"I don't know based on the provided content.\" "
    "Do not invent facts, authorities, sections, names, prices, dates, or explanations."
)

CANONICAL_REFUSAL = "I don't know based on the provided content."

# ---------------------------------------
# HELPERS
# ---------------------------------------
def has_evidence(user_text: str) -> bool:
    t = user_text.lower()
    return ("evidence:" in t) or ("context:" in t)

def is_acronym_only(q: str) -> bool:
    s = q.strip().strip("?").strip()
    if " " in s:
        return False
    if len(s) < 2 or len(s) > 12:
        return False
    return s.isalnum()

# Optional: allow a tiny whitelist of safe “generic” definitions without evidence
# (If you want maximum strictness, keep this set EMPTY)
SAFE_TERMS_NO_EVIDENCE = {
    # keep small; add only if you have consistent definitions in training
    "cemilac", "type certificate", "type approval", "airworthiness", "flight clearance certificate"
}

def looks_like_definition(q: str) -> bool:
    t = q.lower().strip()
    return (
        t.startswith("what is ") or t.startswith("define ") or t.startswith("meaning of ")
        or t.startswith("expand ") or t.startswith("full form ")
    )

def extract_term(q: str) -> str:
    t = q.lower().strip().strip("?")
    for prefix in ["what is ", "define ", "meaning of ", "expand ", "full form "]:
        if t.startswith(prefix):
            return t[len(prefix):].strip()
    return t

# Block obvious out-of-domain / open-world requests unless evidence exists
HALLUCINATION_TRIGGERS = [
    r"\bprice\b", r"\bcost\b", r"\brate\b",
    r"\btime\b", r"\bdate\b", r"\btoday\b", r"\bnow\b",
    r"\bwho is\b", r"\bwhere is\b",
    r"\broute\b", r"\bprocedure\b", r"\bprocess\b", r"\bsteps\b",
    r"\bmarket\b", r"\bbuy\b", r"\bsell\b",
    r"\bbike\b", r"\bengine\b"  # you can remove if you truly want engines allowed WITH evidence
]

def looks_open_world(q: str) -> bool:
    t = q.lower()
    return any(re.search(p, t) for p in HALLUCINATION_TRIGGERS)

# Acronym collisions example (FCC)
ACRONYM_CHOICES = {
    "fcc": ["Flight Clearance Certificate", "Final Certification Criteria"],
}

def disambiguate_acronym(q: str) -> str | None:
    key = q.strip().strip("?").lower()
    if key in ACRONYM_CHOICES and is_acronym_only(q) and not has_evidence(q):
        opts = " or ".join(ACRONYM_CHOICES[key])
        return f"{q.strip().strip('?').upper()} can mean {opts}. Which one do you mean?"
    return None

# ---------------------------------------
# LOAD TOKENIZER + MODEL
# ---------------------------------------
tokenizer = AutoTokenizer.from_pretrained(
    BASE,
    trust_remote_code=True,
    local_files_only=True,
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE,
    device_map="auto",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    trust_remote_code=True,
    local_files_only=True,
)

model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()

# ---------------------------------------
# STRICT GATE (UPDATED)
# ---------------------------------------
def allow_generation(user_text: str) -> bool:
    # Evidence always allows
    if has_evidence(user_text):
        return True

    # Disallow obvious open-world queries without evidence (price/time/who/procedure/etc.)
    if looks_open_world(user_text):
        return False

    # Allow *only* whitelisted definition terms without evidence (optional)
    if looks_like_definition(user_text):
        term = extract_term(user_text)
        return term in SAFE_TERMS_NO_EVIDENCE

    # Everything else requires evidence
    return False

def wrap_user(user_text: str) -> str:
    return f"[STRICT_EVIDENCE_REQUIRED]\n{user_text.strip()}"

# ---------------------------------------
# CHAT
# ---------------------------------------
@torch.inference_mode()
def ask_llm(user_text: str) -> str:
    user_text = user_text.strip()

    # Acronym disambiguation (FCC etc.)
    disamb = disambiguate_acronym(user_text)
    if disamb is not None:
        return disamb

    # Hard gate
    if not allow_generation(user_text):
        return CANONICAL_REFUSAL

    user_wrapped = wrap_user(user_text)

    # Plain prompt (no apply_chat_template; prevents <|assistant|> leaks)
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"User:\n{user_wrapped}\n\n"
        f"Assistant:\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        repetition_penalty=1.10,
        no_repeat_ngram_size=4,
    )

    new_tokens = outputs[0][input_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # Clean leaks
    text = re.sub(r"<\|assistant\|>", "", text).strip()

    # If model outputs anything weird/empty, fall back to refusal
    if not text:
        return CANONICAL_REFUSAL

    return text

# ---------------------------------------
# LOOP
# ---------------------------------------
print("\nSTRICT COMPLIANCE MODE (Evidence-gated)")
print("Type 'exit' to quit.\n")
print("Tip: Paste content like:\n  EVIDENCE: ...\n  QUESTION: ...\n")

while True:
    user_q = input("You: ").strip()
    if user_q.lower() in ["exit", "quit", "bye"]:
        print("Goodbye 👋")
        break

    print("\nAssistant:\n", ask_llm(user_q))
    print("\n----------------------------------------\n")
