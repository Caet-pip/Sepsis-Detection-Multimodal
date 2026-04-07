# Multimodal Clinical Detection

A research repository for disease detection using multimodal approaches — combining language models, structured clinical data, and classical ML. Currently focused on sepsis, with the architecture designed to extend to other conditions (pneumonia, AKI, etc.).

## Structure

```
sepsis_detection/
├── multimodal_stacked/      # Text embeddings (PubMedBERT) + structured vitals (XGBoost) via meta-learning
└── lm_classification_head/  # Fine-tuned medical vs general BERT comparison with classification head
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Stack

- sentence-transformers (`pritamdeka/S-PubMedBert-MS-MARCO`, `bert-base-uncased`)
- PyTorch
- XGBoost
- scikit-learn
- NumPy
