import csv
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import calculate_classification_metrics


DATA_PATH = PROJECT_ROOT / "data" / "sentiment" / "sentiment_test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "distilbert-sst2"
RESULTS_PATH = PROJECT_ROOT / "data" / "sentiment" / "sentiment_results.json"


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(f"Model directory not found: {MODEL_PATH}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(DATA_PATH, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or not {"text", "label"}.issubset(reader.fieldnames):
            raise ValueError("CSV must contain 'text' and 'label' columns.")

        rows = list(reader)

    if not rows:
        raise ValueError("Sentiment dataset is empty.")

    texts = [row["text"] for row in rows]
    true_labels = [int(row["label"]) for row in rows]

    if any(not text.strip() for text in texts):
        raise ValueError("Dataset contains empty text entries.")

    if any(label not in (0, 1) for label in true_labels):
        raise ValueError("Sentiment labels must be 0 or 1.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )
    model.eval()

    predicted_labels = []
    start_time = time.perf_counter()

    batch_size = 32

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]

            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )

            outputs = model(**inputs)
            batch_predictions = outputs.logits.argmax(dim=-1).tolist()
            predicted_labels.extend(batch_predictions)

            print(f"Evaluated {len(predicted_labels)}/{len(texts)}")

    elapsed_time = time.perf_counter() - start_time

    metrics = calculate_classification_metrics(
        true_labels,
        predicted_labels,
    )

    results = {
        "dataset": "SST-2 validation split used as held-out evaluation set",
        "total_examples": len(texts),
        "label_mapping": {"0": "negative", "1": "positive"},
        "average_inference_time_seconds": elapsed_time / len(texts),
        **metrics,
        "predictions": [
            {
                "text": text,
                "true_label": true,
                "predicted_label": predicted,
            }
            for text, true, predicted
            in zip(texts, true_labels, predicted_labels)
        ],
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\nSentiment benchmark complete.")
    print(json.dumps(
        {key: value for key, value in results.items()
         if key != "predictions"},
        indent=4,
    ))
    print(f"\nDetailed results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()