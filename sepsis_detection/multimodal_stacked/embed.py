import random
import numpy as np
from sentence_transformers import SentenceTransformer

random.seed(42)
np.random.seed(42)

sepsis_templates = [
    "Patient presents with high fever of {temp}°F, heart rate {hr} bpm, and altered mental status. "
    "Blood cultures drawn. WBC count elevated at {wbc}K. Lactate level {lactate} mmol/L. "
    "{extra} Started on broad-spectrum antibiotics empirically.",

    "Admitted from ED with suspected sepsis. Temp {temp}°F, tachycardic at {hr} bpm, "
    "BP {sbp}/60 mmHg. Labs show WBC {wbc}K, creatinine {cr} mg/dL, lactate {lactate} mmol/L. "
    "{extra} Blood and urine cultures pending.",

    "ICU transfer for septic shock. Patient is hypotensive with MAP below 65 despite fluid resuscitation. "
    "Temp {temp}°F, HR {hr}, WBC {wbc}K. Lactate rising to {lactate} mmol/L. "
    "{extra} Vasopressors initiated. Infectious disease consulted.",

    "Patient deteriorating with signs of systemic infection. Fever {temp}°F, tachycardia {hr} bpm, "
    "respiratory rate 28. WBC {wbc}K with bandemia. Lactate {lactate} mmol/L, creatinine {cr} mg/dL. "
    "{extra} Sepsis bundle initiated.",

    "Post-surgical patient developing sepsis. Temperature spiking to {temp}°F, heart rate {hr} bpm. "
    "WBC {wbc}K, procalcitonin elevated. Lactate {lactate} mmol/L. BP dropping to {sbp}/55 mmHg. "
    "{extra} Wound cultures obtained, antibiotics broadened.",
]

non_sepsis_templates = [
    "Patient presents for routine follow-up. Vitals stable: temp {temp}°F, HR {hr} bpm, "
    "BP {sbp}/78 mmHg. Labs unremarkable with WBC {wbc}K. {extra} Continue current medications.",

    "Admitted for elective {procedure}. Pre-operative labs within normal limits. "
    "Temp {temp}°F, heart rate {hr} bpm, BP {sbp}/80 mmHg. WBC {wbc}K. "
    "{extra} Patient cleared for surgery.",

    "Patient seen for management of {condition}. Afebrile at {temp}°F, HR {hr} bpm. "
    "WBC {wbc}K, creatinine {cr} mg/dL. No signs of infection. "
    "{extra} Adjusted medications and scheduled follow-up.",

    "Outpatient visit for {complaint}. Vitals normal: temp {temp}°F, HR {hr}, BP {sbp}/75 mmHg. "
    "CBC shows WBC {wbc}K within normal range. {extra} Reassurance provided, no intervention needed.",

    "Stable patient on medical floor. Temp {temp}°F, heart rate {hr} bpm, "
    "BP {sbp}/82 mmHg. Labs stable with WBC {wbc}K, creatinine {cr} mg/dL. "
    "{extra} Discharge planning initiated.",
]

sepsis_extras = [
    "Source likely urinary tract infection with pyuria on UA.",
    "Chest X-ray shows bilateral infiltrates concerning for pneumonia.",
    "Patient has indwelling central line, possible line sepsis.",
    "Abdominal CT shows perforated appendix with peritonitis.",
    "Patient is immunocompromised on chemotherapy.",
    "History of recent hospitalization and MRSA colonization.",
    "Wound site erythematous with purulent drainage.",
    "Patient confused and disoriented, GCS 12.",
    "Bilateral lung crackles, sputum culture positive for gram-negative rods.",
    "Recent travel history with possible tropical infection.",
]

non_sepsis_extras = [
    "Patient reports feeling well overall.",
    "No acute complaints at this time.",
    "Chronic conditions well controlled on current regimen.",
    "Patient exercising regularly and maintaining healthy diet.",
    "Mild seasonal allergies, otherwise asymptomatic.",
    "Follow-up imaging shows no interval change.",
    "Physical therapy progressing well after knee replacement.",
    "Diabetes well managed, HbA1c 6.8%.",
    "Blood pressure well controlled on lisinopril.",
    "Patient recovering well, no complications noted.",
]

non_sepsis_procedures = ["knee arthroscopy", "hernia repair", "cholecystectomy", "cataract surgery", "colonoscopy"]
non_sepsis_conditions = ["type 2 diabetes", "hypertension", "hyperlipidemia", "chronic back pain", "GERD"]
non_sepsis_complaints = ["mild headache", "ankle sprain", "seasonal allergies", "insomnia", "joint stiffness"]


def generate_sepsis_note():
    template = random.choice(sepsis_templates)
    return template.format(
        temp=round(random.uniform(101.5, 104.5), 1),
        hr=random.randint(110, 145),
        sbp=random.randint(70, 90),
        wbc=round(random.uniform(15.0, 30.0), 1),
        cr=round(random.uniform(1.8, 4.5), 1),
        lactate=round(random.uniform(2.5, 8.0), 1),
        extra=random.choice(sepsis_extras),
    )


def generate_non_sepsis_note():
    template = random.choice(non_sepsis_templates)
    return template.format(
        temp=round(random.uniform(97.0, 99.0), 1),
        hr=random.randint(60, 85),
        sbp=random.randint(110, 135),
        wbc=round(random.uniform(4.0, 10.0), 1),
        cr=round(random.uniform(0.7, 1.2), 1),
        extra=random.choice(non_sepsis_extras),
        procedure=random.choice(non_sepsis_procedures),
        condition=random.choice(non_sepsis_conditions),
        complaint=random.choice(non_sepsis_complaints),
    )


notes = []
labels = []

for _ in range(100):
    notes.append(generate_sepsis_note())
    labels.append(1)

for _ in range(100):
    notes.append(generate_non_sepsis_note())
    labels.append(0)

labels = np.array(labels)

import json

with open("outputs/notes.txt", "w") as f:
    for i, note in enumerate(notes):
        f.write(f"[Patient {i}] [Label: {labels[i]}]\n{note}\n\n")

with open("outputs/notes.json", "w") as f:
    json.dump(notes, f)

print("Saved notes.txt and notes.json to outputs/")

print("Loading biomedical encoder...")
model = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO")

print("Encoding 200 notes...")
embeddings = model.encode(notes, show_progress_bar=True, batch_size=32)
embeddings = np.array(embeddings)

print(f"Embedding shape: {embeddings.shape}")

np.save("outputs/embeddings.npy", embeddings)
np.save("outputs/labels.npy", labels)

print("Saved embeddings.npy and labels.npy to outputs/")
