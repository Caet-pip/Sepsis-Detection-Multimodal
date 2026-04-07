import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

X_ids = torch.load("outputs/base_token_ids.pt", weights_only=True)
X_mask = torch.load("outputs/base_token_mask.pt", weights_only=True)
labels = np.load("outputs/labels.npy")
y = torch.tensor(labels, dtype=torch.float32)

print(f"Loaded tokens: {X_ids.shape}, labels: {labels.shape}")


class SepsisClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained("bert-base-uncased")
        self.classifier = nn.Linear(768, 1)

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = output.last_hidden_state[:, 0, :]
        return torch.sigmoid(self.classifier(cls_embedding))


train_idx, test_idx = train_test_split(
    range(len(labels)), test_size=0.2, stratify=labels, random_state=42
)
train_idx = list(train_idx)
test_idx = list(test_idx)

train_dataset = TensorDataset(X_ids[train_idx], X_mask[train_idx], y[train_idx])
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

print("Loading bert-base-uncased...")
model = SepsisClassifier()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
criterion = nn.BCELoss()

print("\n--- Fine-tuning (bert-base-uncased) ---")
model.train()
for epoch in range(5):
    epoch_loss = 0.0
    for batch_ids, batch_mask, batch_labels in train_loader:
        optimizer.zero_grad()
        preds = model(batch_ids, batch_mask).squeeze()
        loss = criterion(preds, batch_labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * len(batch_labels)
    epoch_loss /= len(train_idx)
    print(f"  Epoch {epoch+1}/5 — Loss: {epoch_loss:.4f}")

print("\n--- Evaluation (bert-base-uncased) ---")
model.eval()
with torch.no_grad():
    test_preds = model(X_ids[test_idx], X_mask[test_idx]).squeeze().numpy()

test_labels = labels[test_idx]
print(classification_report(test_labels, (test_preds > 0.5).astype(int), target_names=["No Sepsis", "Sepsis"]))
print(f"AUC-ROC: {roc_auc_score(test_labels, test_preds):.4f}")

print("\n--- Inference on New Notes ---")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

new_notes = [
    "Patient presenting with fever 103.2°F, heart rate 130 bpm, BP 78/50. "
    "WBC 22K, lactate 5.1 mmol/L. Blood cultures drawn, started on vancomycin and meropenem.",

    "Routine annual physical. Patient feels well. Temp 98.4°F, HR 72, BP 122/78. "
    "Labs all within normal limits. Continue statin and metformin.",

    "Patient admitted with abdominal pain. Temp 100.1°F, HR 95 bpm, BP 105/70. "
    "WBC 12.5K, lipase mildly elevated. CT shows possible early cholecystitis. Monitoring.",
]

new_tokens = tokenizer(new_notes, padding=True, truncation=True, max_length=512, return_tensors="pt")
with torch.no_grad():
    new_preds = model(new_tokens["input_ids"], new_tokens["attention_mask"]).squeeze().numpy()

for i, (note, prob) in enumerate(zip(new_notes, new_preds)):
    print(f"\nPatient {i+1}: Sepsis probability = {prob:.4f}")
    print(f"  Note: {note[:80]}...")

torch.save(model.state_dict(), "outputs/finetuned_base_classifier.pt")
print("\nSaved finetuned_base_classifier.pt to outputs/")
