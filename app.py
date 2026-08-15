import os

import gradio as gr
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_ID = os.getenv(
    "MODEL_ID",
    "Rajpeeyush1010/ai-essay-detector"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Load model
# --------------------------------------------------

print(f"Loading model: {MODEL_ID}")
print(f"Using device: {DEVICE}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# --------------------------------------------------
# Prediction
# --------------------------------------------------

def predict_essay(text):

    if not text or len(text.strip()) < 50:
        return (
            "Please enter an essay containing at least 50 characters.",
            0.0,
            0.0
        )

    # Split long essays into overlapping chunks
    encoded = tokenizer(
        text,
        max_length=512,
        truncation=True,
        stride=100,
        return_overflowing_tokens=True,
        padding=True,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )

        ai_scores = probabilities[:, 1].cpu().numpy()

    # Average predictions across chunks
    ai_probability = float(np.mean(ai_scores))
    human_probability = 1.0 - ai_probability

    # Classification threshold
    if ai_probability >= 0.70:
        result = "Likely AI-Generated"
    elif ai_probability <= 0.30:
        result = "Likely Human-Written"
    else:
        result = "Uncertain / Mixed Signal"

    return (
        result,
        round(human_probability * 100, 2),
        round(ai_probability * 100, 2)
    )


# --------------------------------------------------
# Gradio Interface
# --------------------------------------------------

with gr.Blocks(
    title="AI Essay Detector"
) as demo:

    gr.Markdown(
        """
        # AI Essay Detector

        ### Analyze an essay for patterns associated with AI-generated writing.

        This application uses a fine-tuned **RoBERTa** classifier trained on
        human-written and AI-generated essays from multiple sources.

        **Important:** This result is a statistical prediction, not proof of
        AI authorship.
        """
    )

    essay = gr.Textbox(
        label="Essay",
        placeholder="Paste your essay here...",
        lines=15
    )

    analyze_button = gr.Button(
        "Analyze Essay",
        variant="primary"
    )

    result = gr.Textbox(
        label="Detection Result"
    )

    human_score = gr.Number(
        label="Human-Writing Signal (%)"
    )

    ai_score = gr.Number(
        label="AI-Writing Signal (%)"
    )

    analyze_button.click(
        fn=predict_essay,
        inputs=essay,
        outputs=[
            result,
            human_score,
            ai_score
        ]
    )


if __name__ == "__main__":
    demo.launch()