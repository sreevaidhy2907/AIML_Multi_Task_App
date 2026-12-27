import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_FILE = (
    PROJECT_ROOT / "data" / "image_generation_results.csv"
)

RATINGS = [4, 3, 3, 4, 4]


def main():
    if not RESULTS_FILE.is_file():
        raise FileNotFoundError(
            f"Image generation results not found: {RESULTS_FILE}"
        )

    if not RATINGS or any(
        not isinstance(rating, int) or rating < 1 or rating > 5
        for rating in RATINGS
    ):
        raise ValueError("All ratings must be integers between 1 and 5.")

    with open(
        RESULTS_FILE, "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = reader.fieldnames

    if not fieldnames or "user_rating_1_to_5" not in fieldnames:
        raise ValueError("CSV does not contain the user_rating_1_to_5 column.")

    if len(rows) != len(RATINGS):
        raise ValueError(
            f"Expected {len(RATINGS)} images but found {len(rows)}."
        )

    for row, rating in zip(rows, RATINGS):
        row["user_rating_1_to_5"] = rating

    with open(
        RESULTS_FILE, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    average_rating = sum(RATINGS) / len(RATINGS)

    print("Image quality ratings recorded successfully!")
    print(f"Total images rated: {len(RATINGS)}")
    print(f"Average user rating: {average_rating:.2f}/5")
    print(f"Updated file: {RESULTS_FILE}")


if __name__ == "__main__":
    main()