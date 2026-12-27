from pathlib import Path
import csv
import json
import math
import time
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "models" / "gpt2"
DATA_FILE = PROJECT_ROOT / "data" / "next_word" / "next_word_test.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "next_word"
RESULT_FILE = OUTPUT_DIR / "next_word_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "next_word_summary.json"

SEED = 42
BATCH_SIZE = 1
MAX_NEW_TOKENS = 20

GENERATION_SETTINGS = {
    "do_sample": True,
    "top_k": 40,
    "top_p": 0.90,
    "temperature": 0.7,
    "repetition_penalty": 1.2,
    "no_repeat_ngram_size": 3,
}

def main():
    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(f"GPT-2 model not found: {MODEL_PATH}")

    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    device = torch.device("cpu")

    print("Loading GPT-2 model...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    model.to(device)
    model.eval()

    print("GPT-2 loaded successfully!")

    with open(DATA_FILE, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or not {"prompt", "reference"}.issubset(reader.fieldnames):
            raise ValueError("CSV must contain 'prompt' and 'reference' columns.")

        test_data = list(reader)

    if not test_data:
        raise ValueError("Next-word evaluation dataset is empty.")

    results = []
    total_nll = 0.0
    total_tokens = 0
    latencies = []

    print("\nStarting next-word evaluation...\n")

    for index, row in enumerate(test_data, start=1):
        prompt = row["prompt"].strip()
        reference = row["reference"].strip()

        if not prompt or not reference.startswith(prompt):
            raise ValueError(
                f"Example {index}: reference must begin with its prompt."
            )

        full_text = reference

        inputs = tokenizer(
            full_text,
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"].to(device)

        prompt_ids = tokenizer(
            prompt,
            return_tensors="pt",
        )["input_ids"]

        prompt_length = prompt_ids.shape[1]

        if input_ids.shape[1] <= prompt_length:
            raise ValueError(
                f"Example {index}: reference has no continuation tokens."
            )

        labels = input_ids.clone()
        labels[:, :prompt_length] = -100

        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                labels=labels,
            )

            logits = outputs.logits[:, :-1, :].contiguous()
            shifted_labels = labels[:, 1:].contiguous()

            token_losses = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                shifted_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            )

            valid_mask = shifted_labels.view(-1) != -100
            sample_nll = token_losses[valid_mask].sum().item()
            valid_tokens = valid_mask.sum().item()

        total_nll += sample_nll
        total_tokens += valid_tokens

        generation_inputs = tokenizer(
            prompt,
            return_tensors="pt",
        ).to(device)

        start_time = time.perf_counter()

        with torch.inference_mode():
            generated_ids = model.generate(
                **generation_inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                **GENERATION_SETTINGS,
                pad_token_id=tokenizer.eos_token_id,
            )

        latency = time.perf_counter() - start_time
        latencies.append(latency)

        generated_text = tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
        )

        generated_continuation = generated_text[len(prompt):].strip()

        sample_perplexity = math.exp(sample_nll / valid_tokens)

        results.append({
            "prompt": prompt,
            "reference": reference,
            "generated": generated_text,
            "generated_continuation": generated_continuation,
            "perplexity": round(sample_perplexity, 4),
            "generation_latency_seconds": round(latency, 4),
        })

        print(f"Example {index}/{len(test_data)}")
        print(f"Prompt: {prompt}")
        print(f"Reference: {reference}")
        print(f"Generated: {generated_text}")
        print(f"Latency: {latency:.4f} seconds")
        print("-" * 60)

    average_perplexity = math.exp(total_nll / total_tokens)
    average_latency = sum(latencies) / len(latencies)

    with open(RESULT_FILE, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "model": "GPT-2",
        "test_examples": len(results),
        "total_reference_tokens": total_tokens,
        "average_perplexity": round(average_perplexity, 4),
        "average_generation_latency_seconds": round(average_latency, 4),
        "seed": SEED,
        "generation_settings": GENERATION_SETTINGS,
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nEvaluation completed!")
    print(json.dumps(summary, indent=4))
    print(f"Results saved to: {RESULT_FILE}")
    print(f"Summary saved to: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()