import sys
import csv
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tasks.image_generation import generate_image


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "image_generation"
RESULTS_FILE = PROJECT_ROOT / "data" / "image_generation_results.csv"

PROMPTS = [
    "A beautiful sunset over the mountains",
    "A golden retriever playing in a green garden",
    "A futuristic city with flying cars",
    "A peaceful beach with coconut trees",
    "A traditional Indian temple surrounded by greenery",
]

INFERENCE_STEPS = 10


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    results = []

    print("Starting Image Generation Evaluation...\n")

    for index, prompt in enumerate(PROMPTS, start=1):
        print(f"Generating image {index}/{len(PROMPTS)}")
        print(f"Prompt: {prompt}")

        start_time = time.perf_counter()

        image = generate_image(prompt, INFERENCE_STEPS)

        inference_time = time.perf_counter() - start_time

        if image is None or not hasattr(image, "save"):
            raise ValueError(
                f"Image generation failed for prompt {index}: {prompt}"
            )

        image_path = OUTPUT_DIR / f"generated_image_{index}.png"
        image.save(image_path)

        results.append({
            "prompt": prompt,
            "inference_steps": INFERENCE_STEPS,
            "inference_time_seconds": round(inference_time, 3),
            "image_path": str(image_path.relative_to(PROJECT_ROOT)),
            "user_rating_1_to_5": "",
        })

        print(f"Inference time: {inference_time:.3f} seconds")
        print(f"Saved: {image_path}\n")

    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "prompt",
                "inference_steps",
                "inference_time_seconds",
                "image_path",
                "user_rating_1_to_5",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    average_time = sum(
        item["inference_time_seconds"] for item in results
    ) / len(results)

    print("Evaluation completed!")
    print(f"Total images generated: {len(results)}")
    print(f"Average inference time: {average_time:.3f} seconds")
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()