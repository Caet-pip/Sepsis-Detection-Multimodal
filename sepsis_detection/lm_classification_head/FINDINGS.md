# Sepsis Detection Experiment — Findings

## Stage 1: Synthetic Data Fine-tuning

Both models fine-tuned on 200 synthetic clinical notes (100 sepsis, 100 non-sepsis) for 5 epochs with identical hyperparameters (AdamW, lr=2e-5, BCELoss, batch_size=16).

### Training Loss Convergence
| Epoch | PubMedBERT | BERT-base |
|-------|-----------|-----------|
| 1     | 0.6212    | 0.4343    |
| 2     | 0.3531    | 0.0556    |
| 3     | 0.1024    | 0.0101    |
| 4     | 0.0298    | 0.0046    |
| 5     | 0.0122    | 0.0030    |

BERT-base converged faster on synthetic data — expected since the synthetic notes have obvious surface-level keyword patterns that a general English model can latch onto easily. PubMedBERT's richer medical representations take longer to collapse into a simple binary split.

Both achieved AUC 1.0 and perfect classification on the synthetic test set (trivially separable data).

### Inference on 3 New Synthetic Notes
| Patient | PubMedBERT | BERT-base |
|---------|-----------|-----------|
| 1 (clear sepsis) | 0.9961 | 0.9980 |
| 2 (clear non-sepsis) | 0.0093 | 0.0018 |
| 3 (borderline) | 0.0938 | 0.0136 |

PubMedBERT assigns higher risk to the borderline patient (9.4% vs 1.4%) — it recognizes that WBC 12.5K with temp 100.1°F is clinically concerning.

## Stage 2: Data Labeling with LLM

Used Asclepius-Synthetic-Clinical-Notes dataset (158K discharge summaries from HuggingFace). Keyword filtering found 6,130 notes containing "sepsis"/"septic"/"bacteremia"/"septicemia" out of 158K total (~4%).

Labeled 2,000 notes (1,000 keyword-sepsis + 1,000 keyword-non-sepsis) using gpt-oss:120b-cloud via Ollama. The LLM classified based on whether sepsis was the PRIMARY diagnosis vs merely mentioned as a differential.

### Labeling Results
- LLM confirmed SEPSIS: 504
- LLM confirmed NOT_SEPSIS: 1,496
- Keyword-sepsis relabeled to NOT_SEPSIS: 501 (50% false positive rate from keyword matching)
- Keyword-non-sepsis relabeled to SEPSIS: 5

Keyword matching had a ~50% false positive rate — half the notes mentioning "sepsis" were just ruling it out or mentioning it in passing. LLM labeling was essential for clean labels.

Final balanced dataset: 504 sepsis + 504 non-sepsis = 1,008 notes.

## Stage 3: Synthetic-Trained Models Evaluated on Real Data

Both models (trained only on synthetic data) evaluated on 1,008 LLM-labeled real discharge summaries.

### Classification Metrics
| Metric | PubMedBERT | BERT-base |
|--------|-----------|-----------|
| **AUC-ROC** | **0.8680** | **0.6280** |
| Accuracy | 0.5813 | 0.5873 |
| Sepsis Precision | 0.54 | 0.56 |
| Sepsis Recall | 1.00 | 0.78 |
| Sepsis F1 | 0.70 | 0.65 |
| Non-Sepsis Precision | 1.00 | 0.64 |
| Non-Sepsis Recall | 0.16 | 0.40 |
| Non-Sepsis F1 | 0.28 | 0.49 |

### Key Observations
1. **AUC-ROC tells the real story:** PubMedBERT (0.87) ranks patients dramatically better than BERT-base (0.63, barely above random). Medical pretraining gives much better signal on clinical text.
2. **PubMedBERT is over-cautious:** Catches every sepsis patient (recall 1.0) but flags 84% of non-sepsis patients too. Threshold is off from domain shift, but ranking quality is strong.
3. **BERT-base misses sepsis patients:** 22% of sepsis patients missed (recall 0.78) — clinically dangerous.
4. **Accuracy is misleading:** Both ~58%, but the underlying behavior is very different. AUC-ROC is the right metric for threshold-independent comparison.
5. **Medical pretraining matters:** Even trained only on synthetic data, PubMedBERT generalizes to real clinical text far better than a general-purpose encoder.

## Stage 4: Fine-tuning on Real Data

Both models fine-tuned on 806 real LLM-labeled discharge summaries (80/20 split), tested on 202 holdout samples. Same hyperparameters (AdamW, lr=2e-5, BCELoss, batch_size=8, 5 epochs, CPU).

### Training Loss Convergence
| Epoch | PubMedBERT | BERT-base |
|-------|-----------|-----------|
| 1     | 0.4488    | 0.5848    |
| 2     | 0.2488    | 0.3556    |
| 3     | 0.1622    | 0.2160    |
| 4     | 0.0862    | 0.1583    |
| 5     | 0.0448    | 0.1149    |

PubMedBERT now converges faster on real data — the opposite of synthetic data behavior. Medical pretraining gives it a head start on understanding real clinical language, while BERT-base has to learn medical semantics from scratch.

### Classification Metrics (202 test samples)
| Metric | PubMedBERT | BERT-base |
|--------|-----------|-----------|
| **AUC-ROC** | **0.9640** | 0.9366 |
| **Accuracy** | **0.9109** | 0.8812 |
| Sepsis Precision | 0.88 | 0.81 |
| Sepsis Recall | 0.95 | 0.99 |
| Sepsis F1 | 0.91 | 0.89 |
| Non-Sepsis Precision | 0.95 | 0.99 |
| Non-Sepsis Recall | 0.87 | 0.77 |
| Non-Sepsis F1 | 0.91 | 0.87 |

### Key Observations
1. **PubMedBERT still wins:** 3 points higher AUC (0.964 vs 0.937) and accuracy (91% vs 88%) even with real data fine-tuning. Medical pretraining advantage persists.
2. **Gap narrows with real data:** On synthetic-only training the AUC gap was 0.24 (0.87 vs 0.63). With real data fine-tuning it shrinks to 0.03. Real data helps BERT-base compensate for lack of medical pretraining, but doesn't fully close the gap.
3. **PubMedBERT is more balanced:** Roughly equal precision/recall across both classes (0.88/0.95 sepsis, 0.95/0.87 non-sepsis). BERT-base skews cautious — catches 99% of sepsis but misclassifies 23% of non-sepsis patients.
4. **Loss convergence flipped:** On synthetic data BERT-base converged faster (surface-level patterns). On real data PubMedBERT converges faster — medical pretraining provides meaningful head start when notes have real clinical nuance.

### Cross-Stage AUC-ROC Summary
| Training Data | PubMedBERT | BERT-base |
|--------------|-----------|-----------|
| Synthetic only (tested on synthetic) | 1.0000 | 1.0000 |
| Synthetic only (tested on real) | 0.8680 | 0.6280 |
| Real data (tested on real) | 0.9640 | 0.9366 |
