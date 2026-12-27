from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "flan-t5-base"
)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model.eval()


def summarize_text(text):
    if not text or not text.strip():
        return "Please enter text to summarize."

    prompt = (
        "Write a clear, accurate summary of the text below. "
        "Include the main idea and the most important supporting details. "
        "Preserve names, numbers, and key facts. "
        "Do not add information that is not in the text. "
        "Avoid repeating the same point.\n\n"
        f"Text:\n{text.strip()}\n\n"
        "Summary:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=150,
            num_beams=4,
            length_penalty=1.2,
            no_repeat_ngram_size=3,
            do_sample=False,
            early_stopping=True
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)