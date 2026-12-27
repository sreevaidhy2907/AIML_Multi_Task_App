# AI/ML Multi-Task Web Application Using Pre-trained Deep Learning Models

## 1. Project Overview

The **AI/ML Multi-Task Web Application Using Pre-trained Deep Learning Models** is an integrated web application developed using Python and Gradio. It brings together multiple Artificial Intelligence and Machine Learning capabilities through a single, user-friendly interface.

The application uses locally stored pre-trained deep learning models to perform four tasks:

1. Text Summarization
2. Sentiment Analysis
3. Text Generation / Next-Word Prediction
4. Text-to-Image Generation

The project also includes evaluation scripts to measure model performance using appropriate quantitative and qualitative metrics.

## 2. Project Objectives

- Develop an integrated application that demonstrates multiple AI/ML capabilities.
- Implement pre-trained transformer and diffusion models for different tasks.
- Build an interactive interface using Gradio.
- Evaluate model performance using task-specific metrics.
- Organize the project into reusable modules for models, tasks, configuration, and evaluation.
- Support local model inference using downloaded checkpoints.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| Gradio | Web application interface |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Transformer-based models |
| Hugging Face Diffusers | Image generation |
| FLAN-T5 Base | Text summarization |
| DistilBERT | Sentiment analysis |
| GPT-2 | Text generation |
| Tiny Stable Diffusion | Text-to-image generation |
| CLIP | Text-image similarity evaluation |
| PyYAML | Application configuration |
| Scikit-learn | Classification evaluation |
| ROUGE | Summarization evaluation |
| Pandas | Dataset and result handling |

## 4. Application Modules

### 4.1 Text Summarization

**Model:** FLAN-T5 Base

The summarization module accepts an input article or passage and generates a shorter version that captures its main information.

**Evaluation metrics:**
- ROUGE-1
- ROUGE-2
- ROUGE-L
- Summary length ratio
- Inference time

### 4.2 Sentiment Analysis

**Model:** DistilBERT fine-tuned for SST-2

The sentiment analysis module classifies input text into positive or negative sentiment categories.

**Evaluation metrics:**
- Accuracy
- Macro-F1 score
- Confusion matrix
- Inference time

### 4.3 Text Generation / Next-Word Prediction

**Model:** GPT-2

The text generation module accepts an initial text prompt and generates a continuation using probabilistic text generation.

The generation process uses sampling parameters such as temperature, top-k, top-p, and repetition penalty.

**Evaluation metrics:**
- Perplexity
- Generation latency
- Qualitative output inspection

### 4.4 Text-to-Image Generation

**Model:** Tiny Stable Diffusion

The image generation module converts a natural-language prompt into an image using a diffusion-based generative model.

The application supports configurable inference steps.

**Evaluation metrics:**
- CLIPScore for text-image alignment
- Human evaluation rating
- Image generation time

CLIP is used for evaluating generated images; it is not a separate user-facing application task.

## 5. System Architecture

The application follows a modular architecture.

**Application flow:**

1. The user enters an input through the Gradio interface.
2. The relevant task module receives the input.
3. The task module uses its corresponding locally stored pre-trained model.
4. The model generates a prediction or output.
5. The result is displayed in the Gradio interface.
6. Separate evaluation scripts measure model performance and save results.

The application configuration is maintained in `configs/app.yaml`, while model information and paths are maintained in `models/registry.py`.

## 6. Project Structure

```text
AIML_Multi_Task_App/
│
├── app.py
├── README.md
├── requirements.txt
├── Makefile
├── .gitignore
│
├── assets/
│   └── prompts.csv
│
├── configs/
│   └── app.yaml
│
├── data/
│   ├── clipscore_results.csv
│   ├── image_generation_results.csv
│   │
│   ├── next_word/
│   │   └── next_word_test.csv
│   │
│   ├── sentiment/
│   │   ├── sentiment_test.csv
│   │   ├── sentiment_results.json
│   │   └── SST-2/
│   │
│   └── summarization/
│       ├── cnn_dailymail.jsonl
│       ├── evaluation_results.jsonl
│       └── evaluation_summary.json
│
├── eval/
│   ├── bench.py
│   ├── bench_clipscore.py
│   ├── bench_image_generation.py
│   ├── bench_next_word.py
│   ├── bench_sentiment.py
│   ├── metrics.py
│   ├── prepare_sentiment_data.py
│   └── record_image_ratings.py
│
├── examples/
│   ├── app_homepage.png
│   ├── image_generation_example.txt
│   ├── image_generation_output.png
│   ├── next_word_example.txt
│   ├── next_word_output.png
│   ├── sentiment_example.txt
│   ├── sentiment_analysis_output.png
│   ├── summarization_example.txt
│   └── summarization_output.png
│
├── models/
│   ├── registry.py
│   ├── clip-vit-base-patch32/
│   ├── distilbert-sst2/
│   ├── flan-t5-base/
│   ├── gpt2/
│   └── tiny-sd/
│
├── outputs/
│   ├── image_generation/
│   │   ├── generated_image_1.png
│   │   ├── generated_image_2.png
│   │   ├── generated_image_3.png
│   │   ├── generated_image_4.png
│   │   └── generated_image_5.png
│   │
│   └── next_word/
│       ├── next_word_results.csv
│       └── next_word_summary.json
│
└── tasks/
    ├── image_generation.py
    ├── next_word.py
    ├── sentiment.py
    └── summarization.py
```

## 7. Application Screenshots

### 7.1 Application Homepage

The homepage displays the four AI/ML tasks available in the application.

![Application Homepage](examples/app_homepage.png)

### 7.2 Image Generation

The application generates an image based on the user's natural-language prompt.

![Image Generation](examples/image_generation_output.png)

### 7.3 Text Summarization

The application generates a concise summary from the supplied input text.

![Text Summarization](examples/summarization_output.png)

### 7.4 Sentiment Analysis

The application classifies the supplied text as positive or negative.

![Sentiment Analysis](examples/sentiment_analysis_output.png)

### 7.5 Next-Word Prediction

The application generates a continuation based on the initial text prompt.

![Next-Word Prediction](examples/next_word_output.png)

## 8. Configuration and Model Management

The project uses a YAML configuration file to maintain application settings, including:

- Application name and version
- Runtime device
- Random seed setting
- Task enable/disable settings
- Model checkpoint paths
- Default inference parameters
- Evaluation metric definitions

The model registry maintains model names, checkpoint paths, task descriptions, and frameworks.

The application validates the configured model directories before loading the interface.

## 9. Datasets Used

| Task | Dataset / Evaluation Data | Size |
|---|---|---:|
| Text Summarization | CNN/DailyMail subset | 200 examples |
| Sentiment Analysis | SST-2 development dataset | 872 examples |
| Text Generation | Custom next-word evaluation dataset | 10 prompts |
| Image Generation | Evaluation prompts | 5 prompts |

## 10. Model Evaluation and Results

### 10.1 Text Summarization

| Metric | Result |
|---|---:|
| Average ROUGE-1 F1 | 0.2705 |
| Average ROUGE-2 F1 | 0.1045 |
| Average ROUGE-L F1 | 0.2075 |
| Average article length | 555.06 words |
| Average generated summary length | 19.4 words |
| Average summary length ratio | 5.28% |
| Average inference time | 8.02 seconds/example |

**Observation:** The model produces substantially shorter summaries than the original articles. ROUGE scores indicate the degree of overlap between generated summaries and reference summaries. The results also provide scope for improving summary coverage and content preservation.

### 10.2 Sentiment Analysis

| Metric | Result |
|---|---:|
| Accuracy | 91.06% |
| Macro-F1 | 91.04% |
| Average inference time | 0.019 seconds/example |

**Confusion Matrix:**

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 381 | 47 |
| Positive | 31 | 413 |

**Observation:** The DistilBERT model achieved approximately 91% accuracy and macro-F1 on the 872-example evaluation dataset.

### 10.3 Text-to-Image Generation

| Metric | Result |
|---|---:|
| Average CLIPScore | 0.7445 |
| Average human rating | 3.6 / 5 |
| Average generation time | 32.73 seconds/image |

**Observation:** CLIPScore measures semantic alignment between the text prompt and generated image. Human ratings provide a separate subjective assessment of the generated image quality and relevance.

The human evaluation was performed on five generated images and should be interpreted as a small qualitative assessment.

### 10.4 Text Generation / Next-Word Prediction

The GPT-2 module was evaluated using a small dataset of ten prompts. The evaluation includes generated text, generation latency, and perplexity.

An earlier benchmark recorded:

- Average perplexity: 12.0104
- Average generation latency: 0.5895 seconds/example

These are preliminary results from the earlier benchmark implementation. They should not be treated as final results for the revised evaluation script until that script is executed and its output is reviewed.

## 11. How to Run the Application

### Prerequisites

- Python 3.11
- Required Python packages
- Locally available model checkpoint directories

### Step 1: Create a virtual environment

```powershell
python -m venv .venv
```

### Step 2: Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Step 4: Launch the application

```powershell
python app.py
```

### Step 5: Access the interface

Open the local Gradio URL displayed in the