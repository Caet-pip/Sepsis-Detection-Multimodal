# Multimodal Stacked — Sepsis Detection

Combines two modalities through a stacking meta-model:

1. **Text** — synthetic doctor notes → PubMedBERT embeddings → DNN → probability
2. **Structured** — 7 vitals/labs features → XGBoost → probability
3. **Meta-model** — LogisticRegression learns optimal weighting of both probability outputs

## Pipeline

```
embed.py               → Generate 200 synthetic notes, produce embeddings (embeddings.npy, labels.npy)
generate_structured.py → Generate synthetic vitals/labs (heart_rate, temp, WBC, creatinine, BP, age, gender)
train.py               → Train DNN on embeddings via 5-fold CV (nn_probs.npy, note_classifier.pt)
train_xgb.py           → Train XGBoost on structured data via 5-fold CV (xgb_probs.npy)
stack.py               → Train LogisticRegression meta-model on combined probabilities
evaluate.py            → Side-by-side AUC comparison: DNN vs XGBoost vs stacked
```

Run in order: `embed.py → generate_structured.py → train.py → train_xgb.py → stack.py → evaluate.py`

## Key Results (Synthetic Data)

Near-perfect metrics on synthetic data — intentionally separable to validate the stacking architecture. The meta-model correctly learns to weight both modalities.

## Disclaimer

Synthetic data is trivially separable and leads to inflated metrics. This demonstrates the multimodal stacking architecture, not production-ready performance. See `lm_classification_head/` for real data evaluation.

## Notes

- 5-fold cross-validation used throughout to generate out-of-fold probabilities for meta-model training
- XGBoost trained without `diagnosis_code` feature (dominated signal, masked other features)
- `OMP_NUM_THREADS=1` set in `stack.py` to prevent OpenMP/PyTorch thread conflict (segfault)
