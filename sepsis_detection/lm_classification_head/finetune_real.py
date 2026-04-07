import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")
print("Using CPU")

labels = np.load("outputs/real_labels.npy")
y = torch.tensor(labels, dtype=torch.float32)

train_idx, test_idx = train_test_split(
    range(len(labels)), test_size=0.2, stratify=labels, random_state=42
)
train_idx = list(train_idx)
test_idx = list(test_idx)
print(f"Train: {len(train_idx)}, Test: {len(test_idx)}")


class SepsisClassifier(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.classifier = nn.Linear(768, 1)

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = output.last_hidden_state[:, 0, :]
        return torch.sigmoid(self.classifier(cls_embedding))


def train_and_evaluate(model_name, token_ids_path, token_mask_path, save_path):
    print(f"\n{'='*60}")
    print(f"Fine-tuning: {model_name}")
    print(f"{'='*60}")

    X_ids = torch.load(token_ids_path, weights_only=True)
    X_mask = torch.load(token_mask_path, weights_only=True)

    train_dataset = TensorDataset(X_ids[train_idx], X_mask[train_idx], y[train_idx])
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

    model = SepsisClassifier(model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    criterion = nn.BCELoss()

    num_batches = len(train_loader)
    model.train()
    for epoch in range(5):
        epoch_loss = 0.0
        epoch_start = time.time()
        for batch_num, (batch_ids, batch_mask, batch_labels) in enumerate(train_loader):
            batch_ids = batch_ids.to(device)
            batch_mask = batch_mask.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            preds = model(batch_ids, batch_mask).squeeze()
            loss = criterion(preds, batch_labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_labels)
            print(f"  Epoch {epoch+1}/5 — Batch {batch_num+1}/{num_batches} — Loss: {loss.item():.4f}", flush=True)
        epoch_loss /= len(train_idx)
        elapsed = time.time() - epoch_start
        print(f"  Epoch {epoch+1}/5 done — Avg Loss: {epoch_loss:.4f} — Time: {elapsed:.1f}s\n", flush=True)

    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(test_idx), 32):
            batch = test_idx[i:i+32]
            preds = model(X_ids[batch].to(device), X_mask[batch].to(device)).squeeze()
            if preds.dim() == 0:
                preds = preds.unsqueeze(0)
            all_preds.append(preds.cpu())

    all_preds = torch.cat(all_preds).numpy()
    test_labels = labels[test_idx]

    print(f"\n--- Evaluation ({model_name}) ---")
    print(classification_report(test_labels, (all_preds > 0.5).astype(int), target_names=["No Sepsis", "Sepsis"]))
    auc = roc_auc_score(test_labels, all_preds)
    print(f"AUC-ROC: {auc:.4f}")

    torch.save(model.state_dict(), save_path)
    print(f"Saved to {save_path}")

    return auc, all_preds


import sys
run_mode = sys.argv[1] if len(sys.argv) > 1 else "both"

med_auc, med_preds = None, None
base_auc, base_preds = None, None

if run_mode in ("both", "med"):
    med_auc, med_preds = train_and_evaluate(
        "pritamdeka/S-PubMedBert-MS-MARCO",
        "outputs/real_token_ids.pt",
        "outputs/real_token_mask.pt",
        "outputs/real_finetuned_classifier.pt",
    )

if run_mode in ("both", "base"):
    base_auc, base_preds = train_and_evaluate(
        "bert-base-uncased",
        "outputs/real_base_token_ids.pt",
        "outputs/real_base_token_mask.pt",
        "outputs/real_finetuned_base_classifier.pt",
    )

test_labels = labels[test_idx]

print(f"\n{'='*60}")
print("COMPARISON SUMMARY (trained on real data)")
print(f"{'='*60}")
print(f"{'Model':<30} {'AUC-ROC':<10} {'Accuracy':<10}")
print(f"{'-'*50}")
if med_preds is not None:
    med_acc = np.mean((med_preds > 0.5).astype(int) == test_labels)
    print(f"{'PubMedBERT (medical)':<30} {med_auc:<10.4f} {med_acc:<10.4f}")
if base_preds is not None:
    base_acc = np.mean((base_preds > 0.5).astype(int) == test_labels)
    print(f"{'BERT-base (general)':<30} {base_auc:<10.4f} {base_acc:<10.4f}")
