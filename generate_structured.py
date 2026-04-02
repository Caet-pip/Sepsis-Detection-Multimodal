import random
import numpy as np

random.seed(42)
np.random.seed(42)

labels = np.load("outputs/labels.npy")
print(f"Loaded labels: {labels.shape} — Sepsis: {int(labels.sum())}, Non-sepsis: {int(len(labels) - labels.sum())}")

n = len(labels)
structured = np.zeros((n, 7))

for i in range(n):
    if labels[i] == 1:  # sepsis
        heart_rate = np.random.normal(120, 15)
        temperature = np.random.normal(102.5, 1.5)
        wbc = np.random.normal(20.0, 5.0)
        creatinine = np.random.normal(2.8, 0.8)
        systolic_bp = np.random.normal(82, 10)
        age = np.random.normal(62, 12)
        gender = random.randint(0, 1)
    else:  # non-sepsis
        heart_rate = np.random.normal(75, 10)
        temperature = np.random.normal(98.2, 0.6)
        wbc = np.random.normal(7.0, 2.0)
        creatinine = np.random.normal(0.9, 0.2)
        systolic_bp = np.random.normal(122, 10)
        age = np.random.normal(50, 15)
        gender = random.randint(0, 1)

    structured[i] = [heart_rate, temperature, wbc, creatinine, systolic_bp, age, gender]

feature_names = ["heart_rate", "temperature", "wbc", "creatinine", "systolic_bp", "age", "gender"]

print(f"\nStructured data shape: {structured.shape}")
print(f"\n{'Feature':<15} {'Sepsis Mean':>12} {'Non-Sep Mean':>13}")
print("-" * 42)
for j, name in enumerate(feature_names):
    sep_mean = structured[labels == 1, j].mean()
    non_mean = structured[labels == 0, j].mean()
    print(f"{name:<15} {sep_mean:>12.2f} {non_mean:>13.2f}")

np.save("outputs/structured.npy", structured)
print("\nSaved structured.npy to outputs/")
