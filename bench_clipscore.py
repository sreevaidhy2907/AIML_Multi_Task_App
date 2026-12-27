import csv
import torch
from pathlib import Path
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "clip-vit-base-patch32"
IMAGE_DIR = PROJECT_ROOT / "outputs" / "image_generation"
RESULT_FILE = PROJECT_ROOT / "data" / "clipscore_results.csv"

PROMPTS = [
    "A beautiful sunset over the mountains",
    "A golden retriever playing in a green garden",
    "A futuristic city with flying cars",
    "A peaceful beach with coconut trees",
    "A traditional Indian temple surrounded by greenery",
]


def main():
    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(f"CLIP model not found: {MODEL_PATH}")

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("Loading CLIP model...")

    device = torch.device("cpu")

    model = CLIPModel.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    processor = CLIPProcessor.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    model.to(device)
    model.eval()

    print("CLIP model ready!")
    print("\nStarting CLIPScore evaluation...\n")

    results = []

    for i, prompt in enumerate(PROMPTS, start=1):
        image_path = IMAGE_DIR / f"generated_image_{i}.png"

        if not image_path.is_file():
            print(f"Image not found: {image_path}")
            continue

        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")

        inputs = processor(
            text=[prompt],
            images=image,
            return_tensors="pt",
            padding=True,
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = model(**inputs)

            image_embedding = torch.nn.functional.normalize(
                outputs.image_embeds, p=2, dim=-1
            )

            text_embedding = torch.nn.functional.normalize(
                outputs.text_embeds, p=2, dim=-1
            )

            cosine_similarity = (
                image_embedding * text_embedding
            ).sum(dim=-1).item()

            clip_score = 2.5 * max(cosine_similarity, 0)

        results.append({
            "image": image_path.name,
            "prompt": prompt,
            "cosine_similarity": round(cosine_similarity, 4),
            "clipscore": round(clip_score, 4),
        })

        print(f"Image {i}: {image_path.name}")
        print(f"Cosine Similarity: {cosine_similarity:.4f}")
        print(f"CLIPScore: {clip_score:.4f}")
        print("-" * 45)

    if not results:
        raise ValueError("No images were evaluated.")

    with open(RESULT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "prompt",
                "cosine_similarity",
                "clipscore",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    average_score = sum(
        item["clipscore"] for item in results
    ) / len(results)

    print("\nEvaluation completed!")
    print(f"Images evaluated: {len(results)}")
    print(f"Average CLIPScore: {average_score:.4f}")
    print(f"Results saved to: {RESULT_FILE}")


if __name__ == "__main__":
    main()