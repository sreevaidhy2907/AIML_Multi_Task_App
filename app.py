import gradio as gr
import yaml
from pathlib import Path

from tasks.sentiment import analyze_sentiment
from tasks.summarization import summarize_text
from tasks.next_word import predict_next_words
from tasks.image_generation import generate_image

from models.registry import validate_model_paths


# --------------------------------------------------
# 1. Load application configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "app.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

if not CONFIG:
    raise ValueError("Application configuration is empty.")

# Validate registered local model directories
validate_model_paths()

APP_NAME = CONFIG["application"]["name"]
TASKS = CONFIG["tasks"]


# --------------------------------------------------
# 2. Build Gradio application
# --------------------------------------------------

with gr.Blocks(title=APP_NAME) as app:

    gr.Markdown(
        """
        # AI/ML Multi-Task Web App

        An integrated application demonstrating four Artificial Intelligence
        and Machine Learning capabilities using locally hosted models.

        **Available Tasks:** Image Generation | Text Summarization |
        Sentiment Analysis | Next-Word Prediction
        """
    )

    # 1. Image Generation
    if TASKS["image_generation"]["enabled"]:
        with gr.Tab("Image Generation"):
            gr.Markdown("### Generate images from text prompts")

            prompt_input = gr.Textbox(
                label="Image Prompt",
                placeholder="Describe the image you want...",
                lines=3
            )

            steps_input = gr.Slider(
                minimum=5,
                maximum=20,
                value=TASKS["image_generation"]["default_inference_steps"],
                step=1,
                label="Inference Steps"
            )

            generate_button = gr.Button("Generate Image")

            image_output = gr.Image(
                label="Generated Image",
                type="pil"
            )

            generate_button.click(
                fn=generate_image,
                inputs=[prompt_input, steps_input],
                outputs=image_output
            )

    # 2. Text Summarization
    if TASKS["summarization"]["enabled"]:
        with gr.Tab("Summarization"):
            gr.Markdown("### Summarize long articles or text")

            summary_input = gr.Textbox(
                label="Input Text",
                placeholder="Paste a long paragraph or article here...",
                lines=8
            )

            summary_button = gr.Button("Summarize")

            summary_output = gr.Textbox(
                label="Generated Summary",
                lines=5,
                interactive=False
            )

            summary_button.click(
                fn=summarize_text,
                inputs=summary_input,
                outputs=summary_output
            )

    # 3. Sentiment Analysis
    if TASKS["sentiment_analysis"]["enabled"]:
        with gr.Tab("Sentiment Analysis"):
            gr.Markdown("### Identify the sentiment expressed in text")

            sentiment_input = gr.Textbox(
                label="Input Text",
                placeholder="Example: The product is excellent!",
                lines=4
            )

            sentiment_button = gr.Button("Analyze Sentiment")

            sentiment_output = gr.Textbox(
                label="Sentiment Result",
                interactive=False
            )

            sentiment_button.click(
                fn=analyze_sentiment,
                inputs=sentiment_input,
                outputs=sentiment_output
            )

    # 4. Next-Word Prediction
    if TASKS["next_word_prediction"]["enabled"]:
        with gr.Tab("Next-Word Prediction"):
            gr.Markdown(
                """
                ### Generate text continuations

                Enter a starting phrase and GPT-2 will generate a continuation.
                """
            )

            next_word_input = gr.Textbox(
                label="Starting Text",
                placeholder="Example: Artificial intelligence is...",
                lines=3
            )

            next_word_length = gr.Slider(
                minimum=5,
                maximum=50,
                value=TASKS["next_word_prediction"]["max_new_tokens"],
                step=5,
                label="Maximum New Tokens"
            )

            next_word_button = gr.Button("Generate Continuation")

            next_word_output = gr.Textbox(
                label="Generated Text",
                lines=6,
                interactive=False
            )

            next_word_button.click(
                fn=predict_next_words,
                inputs=[next_word_input, next_word_length],
                outputs=next_word_output
            )


# --------------------------------------------------
# 3. Launch application
# --------------------------------------------------

if __name__ == "__main__":
    app.launch()