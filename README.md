# AI Essay Detector

A transformer-based AI essay detection system that classifies text as likely human-written or AI-generated.

The project uses a fine-tuned **RoBERTa-base** transformer trained on a large dataset containing human-written essays and AI-generated text from multiple language models.

> **Important:** AI detection is inherently probabilistic. The prediction produced by this system should be treated as a statistical signal, not definitive proof of AI authorship.

---

## Project Overview

AI-generated text has become increasingly difficult to distinguish from human writing.

This project explores a machine-learning approach for detecting AI-generated essays by fine-tuning a pretrained transformer model on labeled human-written and AI-generated text.

The system provides a simple Gradio interface where a user can paste an essay and receive:

- Detection classification
- Human-writing signal
- AI-writing signal

Long essays are divided into overlapping chunks before prediction, and the final result is calculated by aggregating the chunk-level predictions.

---

## Features

- Transformer-based text classification
- Fine-tuned RoBERTa-base model
- Human vs AI binary classification
- Multiple AI-generation sources in the training data
- Support for long essays through overlapping text chunks
- Gradio web interface
- GPU acceleration when available
- Confidence-style statistical signals
- Reproducible training notebook

---

## System Architecture

```text
                 Essay
                   |
                   v
            Text Preprocessing
                   |
                   v
          RoBERTa Tokenization
                   |
                   v
        512-token overlapping chunks
                   |
                   v
          Fine-tuned RoBERTa
                   |
                   v
          Classification Scores
              /           \
             /             \
            v               v
     Human Signal       AI Signal
             \             /
              \           /
               v         v
             Final Prediction
                   |
                   v
              Gradio UI