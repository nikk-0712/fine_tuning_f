#!/usr/bin/env python3
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# -------------------------------------------------
# PATHS (EDIT ONLY THESE IF NEEDED)
# -------------------------------------------------
BASE_MODEL_PATH = "/home/cemilac/Documents/Fine_Tunning/models/Qwen2.5-7B-Instruct-1M"
ADAPTER_PATH    = "/home/cemilac/Documents/Fine_Tunning/output_adapters/qwen2.5-7b-chat-lora"

# -------------------------------------------------
# SYSTEM PROMPT (same as training)
# -------------------------------------------------
SYSTEM_PROMPT = (
    "You are an airworthiness compliance assistant for Indian military aviation. "
    "Answer strictly based on the provided regulatory content. "
    "If the answer is not available in the provided content, say exactly: "
    "\"I don't know based on the provided content.\" "
    "Do not invent facts, authorities, sections, or explanations."
)

# -------------------------------------------------
# GENERATION SETTINGS (quality testing)
# -------------------------------------------------
MAX_NEW_TOKENS = 256
TEMPERATURE    = 0.0   # keep 0.0 for deterministic evaluation
TOP_P          = 0.9

# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    print("🔹 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH,
        use_fast=True,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("🔹 Loading base model...")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )

    print("🔹 Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()

    print("\n✅ Adapter loaded successfully")
    print("=== Adapter Quality Test CLI ===")
    print("Type 'exit' to quit\n")

    while True:
        try:
            question = input("Q> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            break

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        # Use chat template if available (Qwen)
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            prompt = (
                f"SYSTEM:\n{SYSTEM_PROMPT}\n\n"
                f"USER:\n{question}\n\n"
                f"ASSISTANT:\n"
            )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,           # deterministic
                temperature=TEMPERATURE,
                top_p=TOP_P,
                pad_token_id=tokenizer.eos_token_id,
            )

        decoded = tokenizer.decode(output[0], skip_special_tokens=True)

        # Extract assistant response cleanly
        if "ASSISTANT:" in decoded:
            answer = decoded.split("ASSISTANT:", 1)[-1].strip()
        else:
            prompt_decoded = tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)
            answer = decoded[len(prompt_decoded):].strip()

        print(f"A> {answer}\n")


if __name__ == "__main__":
    main()
