import math
import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer


def calculate_metrics(article, reference, generated):
    """Calculate ROUGE scores and summary length ratio."""

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    scores = scorer.score(reference, generated)

    article_words = len(article.split())
    reference_words = len(reference.split())
    generated_words = len(generated.split())

    length_ratio = (
        generated_words / article_words
        if article_words > 0
        else 0
    )

    return {
        "rouge1_f1": scores["rouge1"].fmeasure,
        "rouge2_f1": scores["rouge2"].fmeasure,
        "rougeL_f1": scores["rougeL"].fmeasure,
        "article_words": article_words,
        "reference_words": reference_words,
        "generated_words": generated_words,
        "summary_length_ratio": length_ratio,
    }


def calculate_classification_metrics(true_labels, predicted_labels):
    """Calculate accuracy, macro-F1, and a 2-class confusion matrix."""

    if len(true_labels) != len(predicted_labels):
        raise ValueError(
            "True and predicted labels must have the same length."
        )

    if len(true_labels) == 0:
        raise ValueError("No examples were provided for evaluation.")

    if any(label not in [0, 1] for label in true_labels + predicted_labels):
        raise ValueError("Labels must be encoded as 0 or 1.")

    correct = sum(
        true == predicted
        for true, predicted in zip(true_labels, predicted_labels)
    )

    accuracy = correct / len(true_labels)

    # Rows represent true labels; columns represent predicted labels.
    confusion_matrix = [[0, 0], [0, 0]]

    for true, predicted in zip(true_labels, predicted_labels):
        confusion_matrix[true][predicted] += 1

    f1_scores = []

    for label in [0, 1]:
        true_positive = confusion_matrix[label][label]

        false_positive = sum(
            confusion_matrix[other][label]
            for other in [0, 1] if other != label
        )

        false_negative = sum(
            confusion_matrix[label][other]
            for other in [0, 1] if other != label
        )

        denominator = (
            2 * true_positive + false_positive + false_negative
        )

        f1 = (
            (2 * true_positive) / denominator
            if denominator > 0
            else 0.0
        )

        f1_scores.append(f1)

    return {
        "accuracy": accuracy,
        "macro_f1": sum(f1_scores) / 2,
        "confusion_matrix": confusion_matrix,
    }


def calculate_clipscore(image_embeddings, text_embeddings):
    """
    Calculate CLIPScore using image and text embeddings.

    Inputs should be corresponding image and text embeddings
    produced by a CLIP model.
    """

    image_embeddings = F.normalize(image_embeddings, p=2, dim=-1)
    text_embeddings = F.normalize(text_embeddings, p=2, dim=-1)

    cosine_scores = F.cosine_similarity(
        image_embeddings,
        text_embeddings,
        dim=-1
    )

    clip_scores = 2.5 * torch.clamp(cosine_scores, min=0.0)

    return {
        "average_cosine_similarity": cosine_scores.mean().item(),
        "average_clipscore": clip_scores.mean().item(),
        "individual_clipscores": clip_scores.tolist(),
    }


def calculate_perplexity(total_negative_log_likelihood, total_tokens):
    """
    Calculate perplexity from total negative log likelihood
    and the number of scored tokens.
    """

    if total_tokens <= 0:
        raise ValueError("Total token count must be greater than zero.")

    if total_negative_log_likelihood < 0:
        raise ValueError("Negative log likelihood cannot be negative.")

    average_loss = total_negative_log_likelihood / total_tokens

    try:
        perplexity = math.exp(average_loss)
    except OverflowError:
        perplexity = float("inf")

    return {
        "average_loss": average_loss,
        "perplexity": perplexity,
    }


def calculate_average_inference_time(inference_times):
    """Calculate average inference time in seconds."""

    if not inference_times:
        raise ValueError("No inference times were provided.")

    if any(t < 0 for t in inference_times):
        raise ValueError("Inference times cannot be negative.")

    return {
        "average_inference_time_seconds": (
            sum(inference_times) / len(inference_times)
        ),
        "total_inference_time_seconds": sum(inference_times),
        "number_of_examples": len(inference_times),
    }