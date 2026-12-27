from pathlib import Path
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline

analyzer = SentimentIntensityAnalyzer()

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "distilbert-sst2"
)

sentiment_model = pipeline(
    "sentiment-analysis",
    model=str(MODEL_PATH),
    tokenizer=str(MODEL_PATH),
    local_files_only=True
)


def analyze_sentiment(text):
    if not text or not text.strip():
        return "Please enter some text."

    text = text.strip()

    # VADER detects neutral wording.
    vader_score = analyzer.polarity_scores(text)["compound"]

    if abs(vader_score) < 0.05:
        return f"Neutral sentiment\nVADER score: {vader_score:.3f}"

    # DistilBERT classifies non-neutral text as positive or negative.
    result = sentiment_model(text)[0]
    label = result["label"].capitalize()
    score = result["score"]

    return f"{label} sentiment\nDistilBERT score: {score:.3f}"