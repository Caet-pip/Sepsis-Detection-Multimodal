import json
import numpy as np
import torch
from transformers import AutoTokenizer

with open("outputs/real_notes.json") as f:
    dataset = json.load(f)

notes = [d["note"] for d in dataset]
labels = np.array([d["label"] for d in dataset])
print(f"Loaded {len(notes)} notes — {int(labels.sum())} sepsis, {int(len(labels) - labels.sum())} non-sepsis")

print("Tokenizing with PubMedBERT...")
med_tokenizer = AutoTokenizer.from_pretrained("pritamdeka/S-PubMedBert-MS-MARCO")
med_tokens = med_tokenizer(notes, padding=True, truncation=True, max_length=512, return_tensors="pt")
torch.save(med_tokens["input_ids"], "outputs/real_token_ids.pt")
torch.save(med_tokens["attention_mask"], "outputs/real_token_mask.pt")
print(f"PubMedBERT token IDs shape: {med_tokens['input_ids'].shape}")

print("Tokenizing with bert-base-uncased...")
base_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
base_tokens = base_tokenizer(notes, padding=True, truncation=True, max_length=512, return_tensors="pt")
torch.save(base_tokens["input_ids"], "outputs/real_base_token_ids.pt")
torch.save(base_tokens["attention_mask"], "outputs/real_base_token_mask.pt")

print(f"Base BERT token IDs shape: {base_tokens['input_ids'].shape}")

np.save("outputs/real_labels.npy", labels)
print("Saved all tokenized data to outputs/")
