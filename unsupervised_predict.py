# ======================================================================
#  INFERENCE-ONLY SCRIPT USING A FINETUNED TRANSFORMER ON CUSTOM DATA
#  - Preprocess custom dataset
#  - Use Trainer.predict() for inference
#  - Compute ROC curves (if true labels exist)
#  - Save predictions
# ======================================================================

import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset

# -----------------------------
# USER CONFIG
# -----------------------------
MODEL_DIR = "C:/Users/maksu/Downloads/results/roberta-base-finetuned-financial"   # directory where the fine-tuned model was saved
CUSTOM_DATA_PATH = "canadian_bank_feedback.csv"
TEXT_COL = "feedback"        # text column
LABEL_COL = "label"           # ONLY used if labels exist
MAX_LEN = 256
BATCH_SIZE = 16


# ======================================================================
# 1. LOAD CUSTOM DATASET
# ======================================================================
df = pd.read_csv(CUSTOM_DATA_PATH)
df = df[df[TEXT_COL].astype(str).str.strip() != ""].reset_index(drop=True)

texts = df[TEXT_COL].astype(str).tolist()

# Check if user provided true labels
has_labels = LABEL_COL in df.columns and df[LABEL_COL].nunique() > 1
true_labels = df[LABEL_COL].tolist() if has_labels else None


# ======================================================================
# 2. LOAD TOKENIZER + MODEL
# ======================================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

# Load label mapping
try:
    import json
    with open(f"{MODEL_DIR}/label_map.json", "r") as f:
        id2label = json.load(f)
    id2label = {int(k): v for k, v in id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
except:
    print("⚠ No label_map.json found — using numeric labels.")
    id2label = None
    label2id = None


# ======================================================================
# 3. CUSTOM PyTorch DATASET
# ======================================================================
class ComplaintDataset(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN
        )
        return {
            "input_ids": torch.tensor(encoding["input_ids"]),
            "attention_mask": torch.tensor(encoding["attention_mask"])
        }


dataset = ComplaintDataset(texts)

# ======================================================================
# 4. USE TRAINER.PREDICT()
# ======================================================================
args = TrainingArguments(
    output_dir="tmp_inference",
    per_device_eval_batch_size=BATCH_SIZE,
    dataloader_drop_last=False
)

trainer = Trainer(
    model=model,
    args=args,
    tokenizer=tokenizer
)

print("Running inference with Trainer.predict()...")
pred_output = trainer.predict(dataset)

logits = pred_output.predictions
pred_ids = np.argmax(logits, axis=-1)

if id2label:
    pred_labels = [id2label[i] for i in pred_ids]
else:
    pred_labels = pred_ids

df["predicted_label"] = pred_labels


# ======================================================================
# 5. MULTI-CLASS ROC CURVES (ONLY IF TRUE LABELS EXIST)
# ======================================================================
if has_labels:
    print("Plotting ROC curves (true labels detected)...")

    classes = sorted(list(label2id.values()))
    y_true_bin = label_binarize([label2id[l] for l in true_labels], classes=classes)
    y_score = logits

    plt.figure(figsize=(10, 7))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{id2label[cls]} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multi-Class ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.show()
else:
    print("No true labels → skipping ROC curves.")


# ======================================================================
# 6. VISUALIZE PREDICTED LABEL DISTRIBUTION
# ======================================================================
plt.figure(figsize=(9, 5))
df["predicted_label"].value_counts().plot(kind="bar")
plt.title("Predicted Category Distribution (Custom Data)")
plt.xlabel("Category")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# ======================================================================
# 7. SAVE OUTPUT
# ======================================================================
OUTPUT_FILE = "custom_predictions_final.csv"
df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved predictions to: {OUTPUT_FILE}")
