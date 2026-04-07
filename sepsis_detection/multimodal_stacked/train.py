import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.metrics import classification_report, roc_auc_score
from sentence_transformers import SentenceTransformer

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

embeddings = np.load("outputs/embeddings.npy")
labels = np.load("outputs/labels.npy")
print(f"Loaded embeddings: {embeddings.shape}, labels: {labels.shape}")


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


def train_model(X_train, y_train, epochs=30):
    model = SepsisNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCELoss()

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            preds = model(X_batch).squeeze()
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(X_batch)
        epoch_loss /= len(X_train)
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{epochs} — Loss: {epoch_loss:.4f}")

    return model


print("\n--- 5-Fold Cross Validation ---")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
nn_probs = np.zeros(len(labels))

for fold, (train_idx, val_idx) in enumerate(kf.split(embeddings)):
    print(f"\nFold {fold+1}/5")
    X_train, y_train = embeddings[train_idx], labels[train_idx]
    X_val = embeddings[val_idx]

    model = train_model(X_train, y_train)

    model.eval()
    with torch.no_grad():
        val_preds = model(torch.tensor(X_val, dtype=torch.float32)).squeeze().numpy()
    nn_probs[val_idx] = val_preds

    fold_auc = roc_auc_score(labels[val_idx], val_preds)
    print(f"  Fold {fold+1} AUC: {fold_auc:.4f}")

print("\n--- Out-of-Fold Evaluation ---")
print(classification_report(labels, (nn_probs > 0.5).astype(int), target_names=["No Sepsis", "Sepsis"]))
print(f"OOF AUC-ROC: {roc_auc_score(labels, nn_probs):.4f}")

np.save("outputs/nn_probs.npy", nn_probs)
print("Saved nn_probs.npy to outputs/")

print("\n--- Training Final Model on All 200 Patients ---")
final_model = train_model(embeddings, labels)
torch.save(final_model.state_dict(), "outputs/note_classifier.pt")
print("Saved note_classifier.pt to outputs/")

print("\n--- Inference on New Notes ---")
new_notes = [
    "Patient presenting with fever 103.2°F, heart rate 130 bpm, BP 78/50. "
    "WBC 22K, lactate 5.1 mmol/L. Blood cultures drawn, started on vancomycin and meropenem.",

    "Routine annual physical. Patient feels well. Temp 98.4°F, HR 72, BP 122/78. "
    "Labs all within normal limits. Continue statin and metformin.",

    "Patient admitted with abdominal pain. Temp 100.1°F, HR 95 bpm, BP 105/70. "
    "WBC 12.5K, lipase mildly elevated. CT shows possible early cholecystitis. Monitoring.",
]

encoder = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO")
new_embeddings = encoder.encode(new_notes)

final_model.eval()
with torch.no_grad():
    new_preds = final_model(torch.tensor(new_embeddings, dtype=torch.float32)).squeeze().numpy()

for i, (note, prob) in enumerate(zip(new_notes, new_preds)):
    print(f"\nPatient {i+1}: Sepsis probability = {prob:.4f}")
    print(f"  Note: {note[:80]}...")
