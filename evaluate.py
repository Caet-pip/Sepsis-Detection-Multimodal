import os
os.environ["OMP_NUM_THREADS"] = "1"

import random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score, f1_score

random.seed(42)
np.random.seed(42)

nn_probs = np.load("outputs/nn_probs.npy")
xgb_probs = np.load("outputs/xgb_probs.npy")
labels = np.load("outputs/labels.npy")

meta_X = np.column_stack([xgb_probs, nn_probs])
meta_model = LogisticRegression(random_state=42)
meta_model.fit(meta_X, labels)
stacked_probs = meta_model.predict_proba(meta_X)[:, 1]

def get_metrics(probs, labels):
    preds = (probs > 0.5).astype(int)
    return {
        "AUC": roc_auc_score(labels, probs),
        "Precision": precision_score(labels, preds),
        "Recall": recall_score(labels, preds),
        "F1": f1_score(labels, preds),
    }

xgb_metrics = get_metrics(xgb_probs, labels)
nn_metrics = get_metrics(nn_probs, labels)
stacked_metrics = get_metrics(stacked_probs, labels)

print("\n" + "=" * 58)
print("        SEPSIS PREDICTION — MODEL COMPARISON")
print("=" * 58)
print(f"\n{'Model':<20} {'AUC':>7} {'Precision':>10} {'Recall':>8} {'F1':>7}")
print("─" * 58)
print(f"{'XGBoost only':<20} {xgb_metrics['AUC']:>7.4f} {xgb_metrics['Precision']:>10.4f} {xgb_metrics['Recall']:>8.4f} {xgb_metrics['F1']:>7.4f}")
print(f"{'Neural Net only':<20} {nn_metrics['AUC']:>7.4f} {nn_metrics['Precision']:>10.4f} {nn_metrics['Recall']:>8.4f} {nn_metrics['F1']:>7.4f}")
print(f"{'Stacked':<20} {stacked_metrics['AUC']:>7.4f} {stacked_metrics['Precision']:>10.4f} {stacked_metrics['Recall']:>8.4f} {stacked_metrics['F1']:>7.4f}")
print("─" * 58)

print(f"\n--- Improvement over best single model ---")
best_single_auc = max(xgb_metrics["AUC"], nn_metrics["AUC"])
delta = stacked_metrics["AUC"] - best_single_auc
print(f"  Stacked AUC delta: {delta:+.4f}")

print(f"\n--- Meta Model Coefficients ---")
print(f"  XGBoost weight: {meta_model.coef_[0][0]:.4f}")
print(f"  Neural Net weight: {meta_model.coef_[0][1]:.4f}")
print(f"  Intercept: {meta_model.intercept_[0]:.4f}")
