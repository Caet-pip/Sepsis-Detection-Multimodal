
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import json

labels = np.load('outputs/real_labels.npy')
train_idx, test_idx = train_test_split(range(len(labels)), test_size=0.2, stratify=labels, random_state=42)
train_idx = list(train_idx)
test_idx = list(test_idx)

class SepsisClassifier(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.classifier = nn.Linear(768, 1)
    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = output.last_hidden_state[:, 0, :]
        return torch.sigmoid(self.classifier(cls_embedding))

def get_all_preds(model_name, weights_path, token_ids_path, token_mask_path):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = SepsisClassifier(model_name)
    model.load_state_dict(torch.load(weights_path, weights_only=True), strict=False)
    model.eval()
    X_ids = torch.load(token_ids_path, weights_only=True)
    X_mask = torch.load(token_mask_path, weights_only=True)
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_ids), 32):
            preds = model(X_ids[i:i+32], X_mask[i:i+32]).squeeze()
            if preds.dim() == 0:
                preds = preds.unsqueeze(0)
            all_preds.append(preds)
    return torch.cat(all_preds).numpy()

print('Getting PubMedBERT predictions on all 1008 samples...')
med_all = get_all_preds('pritamdeka/S-PubMedBert-MS-MARCO', 'outputs/real_finetuned_classifier.pt',
                        'outputs/real_token_ids.pt', 'outputs/real_token_mask.pt')

print('Getting BERT-base predictions on all 1008 samples...')
base_all = get_all_preds('bert-base-uncased', 'outputs/real_finetuned_base_classifier.pt',
                        'outputs/real_base_token_ids.pt', 'outputs/real_base_token_mask.pt')

# Stack the two predictions as features
X_stack = np.column_stack([med_all, base_all])
y = labels

X_train = X_stack[train_idx]
X_test = X_stack[test_idx]
y_train = y[train_idx]
y_test = y[test_idx]

print(f'\nTrain: {len(train_idx)}, Test: {len(test_idx)}')
print(f'Stack features shape: {X_stack.shape}')

# Train meta-model
meta = LogisticRegression()
meta.fit(X_train, y_train)

meta_probs = meta.predict_proba(X_test)[:, 1]
meta_pred = (meta_probs > 0.5).astype(int)

# Individual model results on same test set
med_test = med_all[test_idx]
base_test = base_all[test_idx]

print('\n' + '='*60)
print('PubMedBERT alone (on training holdout)')
print('='*60)
print(classification_report(y_test, (med_test > 0.5).astype(int), target_names=['No Sepsis', 'Sepsis']))
print(f'AUC-ROC: {roc_auc_score(y_test, med_test):.4f}')

print('='*60)
print('BERT-base alone (on training holdout)')
print('='*60)
print(classification_report(y_test, (base_test > 0.5).astype(int), target_names=['No Sepsis', 'Sepsis']))
print(f'AUC-ROC: {roc_auc_score(y_test, base_test):.4f}')

print('='*60)
print('Stacked meta-model (on training holdout)')
print('='*60)
print(classification_report(y_test, meta_pred, target_names=['No Sepsis', 'Sepsis']))
print(f'AUC-ROC: {roc_auc_score(y_test, meta_probs):.4f}')

print(f'\nMeta-model coefficients:')
print(f'  PubMedBERT weight: {meta.coef_[0][0]:.4f}')
print(f'  BERT-base weight:  {meta.coef_[0][1]:.4f}')
print(f'  Intercept:         {meta.intercept_[0]:.4f}')

med_missed = sum((y_test==1) & (med_test<0.5))
base_missed = sum((y_test==1) & (base_test<0.5))
meta_missed = sum((y_test==1) & (meta_pred==0))
med_false = sum((y_test==0) & (med_test>0.5))
base_false = sum((y_test==0) & (base_test>0.5))
meta_false = sum((y_test==0) & (meta_pred==1))

# print(f'\n{\"Model\":<30} {\"AUC\":<8} {\"Missed\":<10} {\"False Alarms\":<12}')
# print('-'*60)
# print(f'{\"PubMedBERT\":<30} {roc_auc_score(y_test, med_test):<8.4f} {med_missed:<10} {med_false:<12}')
# print(f'{\"BERT-base\":<30} {roc_auc_score(y_test, base_test):<8.4f} {base_missed:<10} {base_false:<12}')
# print(f'{\"Stacked (med+base)\":<30} {roc_auc_score(y_test, meta_probs):<8.4f} {meta_missed:<10} {meta_false:<12}')