import json
import numpy as np
import torch
import torch.nn as nn
import requests
from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset
from sklearn.metrics import classification_report, roc_auc_score

ds = load_dataset("starmpcc/Asclepius-Synthetic-Clinical-Notes", split="train")

used_notes = set()
with open("outputs/labeled_notes.json") as f:
    for r in json.load(f):
        used_notes.add(r["note"][:100])
try:
    with open("outputs/eval_notes.json") as f:
        prev = json.load(f)
        for note in prev.get("sepsis", []):
            used_notes.add(note[:100])
        for note in prev.get("non_sepsis", []):
            used_notes.add(note[:100])
except FileNotFoundError:
    pass

print(f"Excluding {len(used_notes)} already-used notes")

sepsis_keywords = ["sepsis", "septic", "septicemia"]
implicit_keywords = ["bacteremia", "organ failure", "vasopressors", "blood cultures positive", "multiorgan", "shock"]

keyword_candidates = []
implicit_candidates = []
non_sepsis_candidates = []
seen = set()

for row in ds:
    pid = row["patient_id"]
    if pid in seen:
        continue
    seen.add(pid)
    note = row["note"]
    if note[:100] in used_notes:
        continue
    lower = note.lower()
    has_sepsis_word = any(kw in lower for kw in sepsis_keywords)
    has_implicit = any(kw in lower for kw in implicit_keywords)

    if has_sepsis_word and len(keyword_candidates) < 60:
        keyword_candidates.append(note)
    elif has_implicit and not has_sepsis_word and len(implicit_candidates) < 30:
        implicit_candidates.append(note)
    elif not has_sepsis_word and not has_implicit and len(non_sepsis_candidates) < 15:
        non_sepsis_candidates.append(note)
    if len(keyword_candidates) >= 60 and len(implicit_candidates) >= 30 and len(non_sepsis_candidates) >= 15:
        break

print(f"Keyword-sepsis candidates: {len(keyword_candidates)}")
print(f"Implicit candidates (no sepsis word): {len(implicit_candidates)}")
print(f"Non-sepsis candidates: {len(non_sepsis_candidates)}")

PROMPT = """Read the following clinical discharge summary and determine whether the patient's PRIMARY diagnosis or condition is sepsis/septic shock.

Rules:
- Answer "SEPSIS" only if sepsis, septic shock, or septicemia is the primary reason for admission or a major complication during the hospital stay
- Answer "NOT_SEPSIS" if sepsis is only mentioned as a ruled-out differential, a concern, or in passing
- Reply with ONLY "SEPSIS" or "NOT_SEPSIS" — nothing else

Clinical Note:
{note}"""

IMPLICIT_PROMPT = """Read the following clinical discharge summary. The word "sepsis" may not appear, but determine whether the patient's clinical picture indicates they had sepsis or septic shock.

Look for: bacteremia, positive blood cultures, organ dysfunction from infection, vasopressor requirement due to infection, multi-organ failure from infection.

Rules:
- Answer "SEPSIS" if the clinical picture strongly indicates sepsis even without the word
- Answer "NOT_SEPSIS" if the patient did not have sepsis
- Reply with ONLY "SEPSIS" or "NOT_SEPSIS" — nothing else

Clinical Note:
{note}"""

confirmed_sepsis_keyword = []
print("\nLabeling keyword-sepsis candidates...")
for i, note in enumerate(keyword_candidates):
    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "gpt-oss:120b-cloud", "prompt": PROMPT.format(note=note), "stream": False},
    )
    label = resp.json()["response"].strip()
    print(f"  Keyword {i+1}/{len(keyword_candidates)}: {label} | {note[:70]}...", flush=True)
    if label == "SEPSIS":
        confirmed_sepsis_keyword.append({"note": note, "type": "keyword"})
    if len(confirmed_sepsis_keyword) >= 10:
        break

confirmed_sepsis_implicit = []
print("\nLabeling implicit candidates (no sepsis word)...")
for i, note in enumerate(implicit_candidates):
    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "gpt-oss:120b-cloud", "prompt": IMPLICIT_PROMPT.format(note=note), "stream": False},
    )
    label = resp.json()["response"].strip()
    print(f"  Implicit {i+1}/{len(implicit_candidates)}: {label} | {note[:70]}...", flush=True)
    if label == "SEPSIS":
        confirmed_sepsis_implicit.append({"note": note, "type": "implicit"})
    if len(confirmed_sepsis_implicit) >= 5:
        break

print(f"\nConfirmed keyword-sepsis: {len(confirmed_sepsis_keyword)}")
print(f"Confirmed implicit-sepsis: {len(confirmed_sepsis_implicit)}")
print(f"Non-sepsis: {len(non_sepsis_candidates)}")

all_entries = confirmed_sepsis_keyword + confirmed_sepsis_implicit
all_notes = [e["note"] for e in all_entries] + non_sepsis_candidates
labels = np.array([1] * len(all_entries) + [0] * len(non_sepsis_candidates))
types = [e["type"] for e in all_entries] + ["non_sepsis"] * len(non_sepsis_candidates)

with open("outputs/eval_notes_v2.json", "w") as f:
    json.dump({"notes": all_notes, "labels": labels.tolist(), "types": types}, f)
print("Saved to outputs/eval_notes_v2.json")


class SepsisClassifier(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.classifier = nn.Linear(768, 1)

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = output.last_hidden_state[:, 0, :]
        return torch.sigmoid(self.classifier(cls_embedding))


def predict(model_name, weights_path, notes):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = SepsisClassifier(model_name)
    model.load_state_dict(torch.load(weights_path, weights_only=True), strict=False)
    model.eval()
    tokens = tokenizer(notes, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        preds = model(tokens["input_ids"], tokens["attention_mask"]).squeeze().numpy()
    return preds


print("\nLoading PubMedBERT...")
med_preds = predict("pritamdeka/S-PubMedBert-MS-MARCO", "outputs/real_finetuned_classifier.pt", all_notes)
print("Loading BERT-base...")
base_preds = predict("bert-base-uncased", "outputs/real_finetuned_base_classifier.pt", all_notes)

n_keyword = len(confirmed_sepsis_keyword)
n_implicit = len(confirmed_sepsis_implicit)
n_sepsis = n_keyword + n_implicit
n_non = len(non_sepsis_candidates)

print(f"\n{'='*80}")
print(f"KEYWORD SEPSIS ({n_keyword}) — word 'sepsis' present, should be close to 1.0")
print(f"{'='*80}")
print(f"{'#':<5} {'PubMedBERT':<12} {'BERT-base':<12} Note Preview")
print(f"{'-'*80}")
for i in range(n_keyword):
    print(f"{i+1:<5} {med_preds[i]:<12.4f} {base_preds[i]:<12.4f} {all_notes[i][:50]}...", flush=True)

print(f"\n{'='*80}")
print(f"IMPLICIT SEPSIS ({n_implicit}) — NO 'sepsis' word, clinical picture indicates sepsis")
print(f"{'='*80}")
print(f"{'#':<5} {'PubMedBERT':<12} {'BERT-base':<12} Note Preview")
print(f"{'-'*80}")
for i in range(n_keyword, n_sepsis):
    print(f"{i+1:<5} {med_preds[i]:<12.4f} {base_preds[i]:<12.4f} {all_notes[i][:50]}...", flush=True)

print(f"\n{'='*80}")
print(f"NON-SEPSIS ({n_non}) — should be close to 0.0")
print(f"{'='*80}")
print(f"{'#':<5} {'PubMedBERT':<12} {'BERT-base':<12} Note Preview")
print(f"{'-'*80}")
for i in range(n_sepsis, len(all_notes)):
    print(f"{i+1:<5} {med_preds[i]:<12.4f} {base_preds[i]:<12.4f} {all_notes[i][:50]}...", flush=True)

print(f"\n{'='*80}")
print("SUMMARY")
print(f"{'='*80}")

# keyword sepsis
med_kw_missed = sum(1 for p in med_preds[:n_keyword] if p < 0.5)
base_kw_missed = sum(1 for p in base_preds[:n_keyword] if p < 0.5)

# implicit sepsis
med_impl_missed = sum(1 for p in med_preds[n_keyword:n_sepsis] if p < 0.5)
base_impl_missed = sum(1 for p in base_preds[n_keyword:n_sepsis] if p < 0.5)

# false alarms
med_false = sum(1 for p in med_preds[n_sepsis:] if p > 0.5)
base_false = sum(1 for p in base_preds[n_sepsis:] if p > 0.5)

print(f"\n{'Metric':<35} {'PubMedBERT':<12} {'BERT-base':<12}")
print(f"{'-'*59}")
print(f"{'Keyword sepsis missed':<35} {med_kw_missed}/{n_keyword:<9} {base_kw_missed}/{n_keyword}")
print(f"{'Implicit sepsis missed':<35} {med_impl_missed}/{n_implicit:<9} {base_impl_missed}/{n_implicit}")
print(f"{'Total sepsis missed':<35} {med_kw_missed+med_impl_missed}/{n_sepsis:<9} {base_kw_missed+base_impl_missed}/{n_sepsis}")
print(f"{'False alarms':<35} {med_false}/{n_non:<9} {base_false}/{n_non}")
print(f"{'Avg keyword sepsis prob':<35} {np.mean(med_preds[:n_keyword]):<12.4f} {np.mean(base_preds[:n_keyword]):<12.4f}")
print(f"{'Avg implicit sepsis prob':<35} {np.mean(med_preds[n_keyword:n_sepsis]):<12.4f} {np.mean(base_preds[n_keyword:n_sepsis]):<12.4f}")
print(f"{'Avg non-sepsis prob':<35} {np.mean(med_preds[n_sepsis:]):<12.4f} {np.mean(base_preds[n_sepsis:]):<12.4f}")

med_auc = roc_auc_score(labels, med_preds)
base_auc = roc_auc_score(labels, base_preds)
print(f"{'AUC-ROC':<35} {med_auc:<12.4f} {base_auc:<12.4f}")
