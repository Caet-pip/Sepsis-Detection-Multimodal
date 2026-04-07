import json
import numpy as np
import torch
from transformers import AutoTokenizer

with open("outputs/notes.json") as f:
    notes = json.load(f)
labels = np.load("outputs/labels.npy")

print(f"Loaded {len(notes)} notes")

print("Tokenizing with PubMedBERT...")
tokenizer = AutoTokenizer.from_pretrained("pritamdeka/S-PubMedBert-MS-MARCO")
tokens = tokenizer(notes, padding=True, truncation=True, max_length=512, return_tensors="pt")

torch.save(tokens["input_ids"], "outputs/token_ids.pt")
torch.save(tokens["attention_mask"], "outputs/token_mask.pt")

print(f"Token IDs shape: {tokens['input_ids'].shape}")
print(f"Labels: {int(labels.sum())} sepsis, {int(len(labels) - labels.sum())} non-sepsis")
print("Saved token_ids.pt, token_mask.pt to outputs/")
