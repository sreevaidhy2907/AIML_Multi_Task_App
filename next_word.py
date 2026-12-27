from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "gpt2"

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model.eval()


def predict_next_words(text, max_new_tokens=20):
    if not text or not text.strip():
        return "Please enter a starting text."

    inputs = tokenizer(text.strip(), return_tensors="pt")

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_k=40,
            top_p=0.90,
            temperature=0.7,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id

        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)