# Install dependencies if needed:
# !pip install transformers pandas torch tqdm

import pandas as pd
import torch
from transformers import pipeline
from tqdm import tqdm
import time

start = time.time()
# ===== CONFIGURATION =====
input_csv = "canadian_bank_feedback.csv"  # your input CSV file
text_column = "feedback"  # column containing the reviews
output_csv = "classified_feedbacks_with_topic.csv"  # where to save the results
batch_size = 32  # adjust based on GPU memory (try 16–64)
model_name = "microsoft/deberta-large-mnli"


# ===== LOAD DATA =====
print(f"Loading data from {input_csv}...")
df = pd.read_csv(input_csv)

if text_column not in df.columns:
    raise ValueError(f"Column '{text_column}' not found in the CSV file.")

texts = df[text_column].fillna("").tolist()

# ===== SET DEVICE =====
device = 0 if torch.cuda.is_available() else -1
print(f"Using {'GPU' if device == 0 else 'CPU'}...")

# ===== LOAD MODEL =====
print(f"Loading pretrained model: {model_name} ...")
classifier = pipeline(
    "zero-shot-classification",
    model=model_name,
    device=device
)

# ===== DEFINE LABELS =====
labels = [
    "checking or savings account",
    "credit card or prepaid card",
    "money transfer, virtual currency, or money service",
    "bank account or service"
]

# ===== PROCESS IN BATCHES =====
predictions = []
print("Starting batch classification...")

for i in tqdm(range(0, len(texts), batch_size), desc="Processing"):
    batch = texts[i:i + batch_size]

    # skip empty text rows
    results = classifier(batch, candidate_labels=labels)

    # For batch outputs, results is a list of dicts
    for result in results:
        if isinstance(result, dict):
            predictions.append(result["labels"][0])
        else:
            predictions.append(None)

# ===== SAVE RESULTS =====
df["predicted_label"] = predictions
df.to_csv(output_csv, index=False)
print(f"\nClassification complete! Results saved to: {output_csv}")

end = time.time()
print('Runtime: ', end - start)
