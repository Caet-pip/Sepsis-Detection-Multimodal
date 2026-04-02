# Sepsis Detection Multimodal

Sepsis prediction using medical embeddings + XGBoost stacking (SERA-inspired).

Combines clinical note embeddings (PubMedBERT) with structured vitals/labs data (XGBoost) through a stacking meta-model to predict sepsis risk.

## Disclaimer

The synthetic clinical data used here is trivial and clearly separable, leading to near-perfect metrics. This project is for illustrative purposes — it demonstrates the multimodal stacking architecture. Will update with tests on real data.

## Pipeline

```
embed.py               → Generate synthetic notes, produce embeddings (embeddings.npy, labels.npy)
generate_structured.py  → Generate synthetic vitals/labs data (structured.npy)
train.py               → Train DNN on embeddings, 5-fold CV (nn_probs.npy, note_classifier.pt)
train_xgb.py           → Train XGBoost on structured data, 5-fold CV (xgb_probs.npy)
stack.py               → Train logistic regression meta-model on combined probabilities
evaluate.py            → Side-by-side comparison of all three models
```

Run in order: `embed.py → generate_structured.py → train.py → train_xgb.py → stack.py → evaluate.py`

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Stack

- sentence-transformers (pritamdeka/S-PubMedBert-MS-MARCO)
- PyTorch
- XGBoost
- scikit-learn
- NumPy
