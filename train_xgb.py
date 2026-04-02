import random
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import classification_report, roc_auc_score

random.seed(42)
np.random.seed(42)

structured = np.load("outputs/structured.npy")
labels = np.load("outputs/labels.npy")
print(f"Loaded structured: {structured.shape}, labels: {labels.shape}")

feature_names = ["heart_rate", "temperature", "wbc", "creatinine", "systolic_bp", "age", "gender"]

print("\n--- 5-Fold Cross Validation ---")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
xgb_probs = np.zeros(len(labels))

for fold, (train_idx, val_idx) in enumerate(kf.split(structured)):
    X_train, y_train = structured[train_idx], labels[train_idx]
    X_val = structured[val_idx]

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        scale_pos_weight=1,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train, verbose=False)

    val_preds = model.predict_proba(X_val)[:, 1]
    xgb_probs[val_idx] = val_preds

    fold_auc = roc_auc_score(labels[val_idx], val_preds)
    print(f"Fold {fold+1}/5 — AUC: {fold_auc:.4f}")

print("\n--- Out-of-Fold Evaluation ---")
print(classification_report(labels, (xgb_probs > 0.5).astype(int), target_names=["No Sepsis", "Sepsis"]))
print(f"OOF AUC-ROC: {roc_auc_score(labels, xgb_probs):.4f}")

np.save("outputs/xgb_probs.npy", xgb_probs)
print("Saved xgb_probs.npy to outputs/")

print("\n--- Feature Importances (final fold model) ---")
importances = model.feature_importances_
for name, imp in sorted(zip(feature_names, importances), key=lambda x: -x[1]):
    print(f"  {name:<15} {imp:.4f}")
