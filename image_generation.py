import torch
import gradio as gr
from diffusers import StableDiffusionPipeline

MODEL_PATH = "models/tiny-sd"

_pipe = None


def load_pipeline():
    global _pipe

    if _pipe is None:
        _pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_PATH,
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        _pipe.to("cpu")

    return _pipe


def generate_image(prompt, steps=10):
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt.")

    pipe = load_pipeline()

    image = pipe(
        prompt.strip(),
        num_inference_steps=int(steps),
        guidance_scale=7.5,
        height=256,
        width=256,
    ).images[0]

    return image