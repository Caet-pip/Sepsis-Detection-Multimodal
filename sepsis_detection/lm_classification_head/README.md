# LM Classification Head — Sepsis Detection

Fine-tunes two BERT variants on clinical notes with an identical classification head, then compares performance on real clinical data. The core question: does a medically pre-trained encoder outperform a general-purpose encoder given identical fine-tuning?

## Models Compared

| Model | Pre-training | Tokenizer |
|---|---|---|
| `pritamdeka/S-PubMedBert-MS-MARCO` | PubMed abstracts + MS-MARCO | Medical vocabulary |
| `bert-base-uncased` | General web text | General vocabulary |

Both use the same classification head: `Linear(768, 1) → Sigmoid`, trained with BCELoss, AdamW lr=2e-5.

## Pipeline

```
label_notes.py          → LLM-label real clinical notes via Ollama (outputs/labeled_notes.json)
tokenize_real.py        → Tokenize labeled notes for both models
finetune_real.py        → Fine-tune PubMedBERT (--med) and/or BERT-base (--base) on real data
evaluate_on_real.py     → Evaluate both models, output predictions + viz_data_v2.json
viz.html                → Interactive visualization of model predictions
```

Also includes synthetic-data scripts:
```
tokenize_notes.py       → Tokenize synthetic notes with PubMedBERT tokenizer
tokenize_notes_base.py  → Tokenize synthetic notes with BERT-base tokenizer
finetune.py             → Fine-tune PubMedBERT on synthetic notes
finetune_base.py        → Fine-tune BERT-base on synthetic notes
stacked_NN.py           → Stacked ensemble of both fine-tuned models via LogisticRegression
```

## Key Results (Real Data — 806 train / 202 test)

| Model | AUC-ROC | Notes |
|---|---|---|
| PubMedBERT | **0.964** | Better calibrated, fewer false alarms |
| BERT-base | 0.937 | Catches more borderline cases, higher false positive rate |
| Stacked ensemble | 0.949 | Meta-model weights PubMedBERT 1.56x over BERT-base |

**Finding:** Domain-specific pre-training matters. PubMedBERT generalizes better from synthetic → real data (AUC 0.87 vs 0.63 before fine-tuning) and converges faster on real clinical text.

## Data

Real notes sourced from the [Asclepius dataset](https://huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes) (HuggingFace). Notes were keyword-filtered for sepsis candidates, then LLM-labeled using Ollama to correct ~50% false positive rate from keyword matching alone.

- 2,000 notes labeled total (1,000 keyword-sepsis, 1,000 non-sepsis)
- Final balanced set: 504 confirmed SEPSIS + 504 NOT_SEPSIS

## Visualization

Open `viz.html` in a browser after running `evaluate_on_real.py`. Shows per-patient predictions for both models with color-coded sepsis categories (keyword sepsis, implicit sepsis, non-sepsis).
