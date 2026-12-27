import sys
import json
import time
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tasks.summarization import summarize_text
from eval.metrics import calculate_metrics


DATA_PATH = PROJECT_ROOT / "data" / "summarization" / "cnn_dailymail.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "summarization" / "evaluation_results.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "data" / "summarization" / "evaluation_summary.json"


def main():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results = []
    total_time = 0

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        examples = [json.loads(line) for line in file if line.strip()]

    if not examples:
        raise ValueError("The summarization dataset is empty.")

    for index, example in enumerate(examples, start=1):
        if "article" not in example or "highlights" not in example:
            raise ValueError(f"Missing article or highlights in example {index}")

        article = example["article"]
        reference = example["highlights"]

        start_time = time.perf_counter()
        generated = summarize_text(article)
        inference_time = time.perf_counter() - start_time
        total_time += inference_time

        metrics = calculate_metrics(article, reference, generated)

        results.append({
            "id": example.get("id", index),
            "inference_time_seconds": inference_time,
            **metrics,
            "generated_summary": generated,
        })

        print(f"Completed {index}/{len(examples)}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    summary = {
        "total_examples": len(results),
        "average_rouge1_f1": mean(r["rouge1_f1"] for r in results),
        "average_rouge2_f1": mean(r["rouge2_f1"] for r in results),
        "average_rougeL_f1": mean(r["rougeL_f1"] for r in results),
        "average_summary_length_ratio": mean(
            r["summary_length_ratio"] for r in results
        ),
        "average_article_words": mean(r["article_words"] for r in results),
        "average_generated_summary_words": mean(
            r["generated_words"] for r in results
        ),
        "average_inference_time_seconds": total_time / len(results),
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nBenchmark complete.")
    print(json.dumps(summary, indent=4))
    print(f"\nPer-example results saved to: {OUTPUT_PATH}")
    print(f"Aggregate metrics saved to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()