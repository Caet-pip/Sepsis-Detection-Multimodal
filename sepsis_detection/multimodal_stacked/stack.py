import os
os.environ["OMP_NUM_THREADS"] = "1"

import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sentence_transformers import SentenceTransformer
import joblib

random.seed(42)
np.random.seed(42)

nn_probs = np.load("outputs/nn_probs.npy")
xgb_probs = np.load("outputs/xgb_probs.npy")
labels = np.load("outputs/labels.npy")

print(f"Loaded nn_probs: {nn_probs.shape}, xgb_probs: {xgb_probs.shape}, labels: {labels.shape}")

meta_X = np.column_stack([xgb_probs, nn_probs])
print(f"Meta feature matrix: {meta_X.shape}")

meta_model = LogisticRegression(random_state=42)
meta_model.fit(meta_X, labels)

meta_preds = meta_model.predict_proba(meta_X)[:, 1]

print("\n--- Stacked Model Evaluation ---")
print(classification_report(labels, (meta_preds > 0.5).astype(int), target_names=["No Sepsis", "Sepsis"]))
print(f"AUC-ROC: {roc_auc_score(labels, meta_preds):.4f}")

print("\n--- Meta Model Coefficients ---")
print(f"  XGBoost weight: {meta_model.coef_[0][0]:.4f}")
print(f"  Neural Net weight: {meta_model.coef_[0][1]:.4f}")
print(f"  Intercept: {meta_model.intercept_[0]:.4f}")

joblib.dump(meta_model, "outputs/meta_model.pkl")
print("\nSaved meta_model.pkl to outputs/")

print("\n--- Inference on New Patients ---")


class SepsisNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


new_notes = [
    "Patient presenting with fever 103.2°F, heart rate 130 bpm, BP 78/50. "
    "WBC 22K, lactate 5.1 mmol/L. Blood cultures drawn, started on vancomycin and meropenem.",

    "Routine annual physical. Patient feels well. Temp 98.4°F, HR 72, BP 122/78. "
    "Labs all within normal limits. Continue statin and metformin.",

    "Patient admitted with abdominal pain. Temp 100.1°F, HR 95 bpm, BP 105/70. "
    "WBC 12.5K, lipase mildly elevated. CT shows possible early cholecystitis. Monitoring.",
]

new_vitals = np.array([
    [130, 103.2, 22.0, 3.1, 78, 58, 1],   # severe sepsis vitals
    [72, 98.4, 6.5, 0.9, 122, 45, 0],      # healthy vitals
    [95, 100.1, 12.5, 1.4, 105, 63, 1],    # borderline vitals
])

import gc
from xgboost import XGBClassifier

structured = np.load("outputs/structured.npy")
xgb_model = XGBClassifier(
    n_estimators=300, max_depth=6, scale_pos_weight=1,
    random_state=42, eval_metric="logloss",
)
xgb_model.fit(structured, labels, verbose=False)
new_xgb_probs = xgb_model.predict_proba(new_vitals)[:, 1]
del xgb_model, structured
gc.collect()

encoder = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO")
new_embeddings = encoder.encode(new_notes)
del encoder
gc.collect()

nn_model = SepsisNet()
nn_model.load_state_dict(torch.load("outputs/note_classifier.pt", weights_only=True))
nn_model.eval()

with torch.no_grad():
    new_nn_probs = nn_model(torch.tensor(new_embeddings, dtype=torch.float32)).squeeze().numpy()
del nn_model
gc.collect()

new_meta_X = np.column_stack([new_xgb_probs, new_nn_probs])
new_final_probs = meta_model.predict_proba(new_meta_X)[:, 1]

for i in range(3):
    print(f"\nPatient {i+1}:")
    print(f"  Note: {new_notes[i][:70]}...")
    print(f"  XGBoost prob:  {new_xgb_probs[i]:.4f}")
    print(f"  Neural Net prob: {new_nn_probs[i]:.4f}")
    print(f"  Stacked prob:  {new_final_probs[i]:.4f}")
