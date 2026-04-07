import sys
import json
import signal
import requests
from datasets import load_dataset

SAVE_PATH = "outputs/labeled_notes.json"

if sys.argv[1:] == ["--reset"]:
    import os
    if os.path.exists(SAVE_PATH):
        os.remove(SAVE_PATH)
        print("Reset — cleared previous progress.")
    sys.exit(0)

try:
    with open(SAVE_PATH) as f:
        results = json.load(f)
    start_from = len(results)
    print(f"Resuming from note {start_from} ({len(results)} already labeled)", flush=True)
except FileNotFoundError:
    results = []
    start_from = 0

ds = load_dataset("starmpcc/Asclepius-Synthetic-Clinical-Notes", split="train")
print(f"Loaded {len(ds)} rows", flush=True)

sepsis_keywords = ["sepsis", "septic", "bacteremia", "septicemia"]
keyword_sepsis = []
keyword_non_sepsis = []
seen = set()

for row in ds:
    pid = row["patient_id"]
    if pid in seen:
        continue
    seen.add(pid)
    note = row["note"]
    if any(kw in note.lower() for kw in sepsis_keywords):
        if len(keyword_sepsis) < 1000:
            keyword_sepsis.append(note)
    else:
        if len(keyword_non_sepsis) < 1000:
            keyword_non_sepsis.append(note)
    if len(keyword_sepsis) >= 1000 and len(keyword_non_sepsis) >= 1000:
        break

all_notes = keyword_sepsis + keyword_non_sepsis
total = len(all_notes)
print(f"Collected {len(keyword_sepsis)} keyword-sepsis, {len(keyword_non_sepsis)} keyword-non-sepsis", flush=True)

if start_from >= total:
    print("All notes already labeled!", flush=True)
    sys.exit(0)

print(f"Labeling notes {start_from} to {total - 1}...\n", flush=True)

PROMPT = """Read the following clinical discharge summary and determine whether the patient's PRIMARY diagnosis or condition is sepsis/septic shock.

Rules:
- Answer "SEPSIS" only if sepsis, septic shock, or septicemia is the primary reason for admission or a major complication during the hospital stay
- Answer "NOT_SEPSIS" if sepsis is only mentioned as a ruled-out differential, a concern, or in passing
- Reply with ONLY "SEPSIS" or "NOT_SEPSIS" — nothing else

Clinical Note:
{note}"""


def save_progress():
    with open(SAVE_PATH, "w") as f:
        json.dump(results, f)
    sepsis_count = sum(1 for r in results if r["llm_label"] == "SEPSIS")
    print(f"\nSaved {len(results)}/{total} labeled notes — SEPSIS: {sepsis_count}, NOT_SEPSIS: {len(results) - sepsis_count}", flush=True)


def handle_interrupt(sig, frame):
    print("\n\nInterrupted! Saving progress...", flush=True)
    save_progress()
    sys.exit(0)


signal.signal(signal.SIGINT, handle_interrupt)
signal.signal(signal.SIGTERM, handle_interrupt)

for i in range(start_from, total):
    note = all_notes[i]
    keyword_label = "keyword_sepsis" if i < len(keyword_sepsis) else "keyword_non_sepsis"
    prompt = PROMPT.format(note=note)

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "gpt-oss:120b-cloud", "prompt": prompt, "stream": False},
    )
    llm_label = resp.json()["response"].strip()

    results.append({"note": note, "keyword_label": keyword_label, "llm_label": llm_label})

    print(f"Note {i}/{total}: keyword={keyword_label:<20} llm={llm_label:<12} | {note[:100]}...", flush=True)

save_progress()

flipped_to_not = sum(1 for r in results if r["keyword_label"] == "keyword_sepsis" and r["llm_label"] == "NOT_SEPSIS")
flipped_to_yes = sum(1 for r in results if r["keyword_label"] == "keyword_non_sepsis" and r["llm_label"] == "SEPSIS")
print(f"Keyword-sepsis relabeled to NOT_SEPSIS: {flipped_to_not}", flush=True)
print(f"Keyword-non-sepsis relabeled to SEPSIS: {flipped_to_yes}", flush=True)
