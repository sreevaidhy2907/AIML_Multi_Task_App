import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_PATH = (
    PROJECT_ROOT / "data" / "sentiment" / "SST-2" / "dev.tsv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "sentiment" / "sentiment_test.csv"
)


def main():
    if not SOURCE_PATH.is_file():
        raise FileNotFoundError(
            f"SST-2 source dataset not found: {SOURCE_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with open(SOURCE_PATH, "r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")

        required_columns = {"sentence", "label"}

        if not reader.fieldnames or not required_columns.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                "Source TSV must contain 'sentence' and 'label' columns."
            )

        with open(
            OUTPUT_PATH, "w", encoding="utf-8", newline=""
        ) as output:
            writer = csv.DictWriter(
                output,
                fieldnames=["text", "label"],
            )

            writer.writeheader()

            for row in reader:
                sentence = row["sentence"].strip()
                label = int(row["label"])

                if not sentence:
                    raise ValueError(
                        f"Empty sentence found at row {count + 2}"
                    )

                if label not in (0, 1):
                    raise ValueError(
                        f"Invalid sentiment label: {label}"
                    )

                writer.writerow({
                    "text": sentence,
                    "label": label,
                })

                count += 1

    print(f"Saved {count} labeled examples to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()