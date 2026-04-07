import json
import numpy as np
import torch
from transformers import AutoTokenizer

with open("outputs/notes.json") as f:
    notes = json.load(f)
labels = np.load("outputs/labels.npy")

print(f"Loaded {len(notes)} notes")

print("Tokenizing with bert-base-uncased...")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
tokens = tokenizer(notes, padding=True, truncation=True, max_length=512, return_tensors="pt")

torch.save(tokens["input_ids"], "outputs/base_token_ids.pt")
torch.save(tokens["attention_mask"], "outputs/base_token_mask.pt")

print(f"Token IDs shape: {tokens['input_ids'].shape}")
print(f"Labels: {int(labels.sum())} sepsis, {int(len(labels) - labels.sum())} non-sepsis")
print("Saved base_token_ids.pt, base_token_mask.pt to outputs/")
