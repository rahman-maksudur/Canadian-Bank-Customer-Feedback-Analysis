# auto_label_fixed.py
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from tqdm import tqdm
import torch

# === 1. File paths ===
input_file = "canadian_bank_feedback.csv"   # <-- replace with your file path
output_file = "customer_feedback_labeled.csv"
text_column = "feedback"               # <-- change if your column name differs

# === 2. Load data ===
df = pd.read_csv(input_file)
df = df.dropna(subset=[text_column])

# === 3. Load model ===
model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

device = 0 if torch.cuda.is_available() else -1
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model=model,
    tokenizer=tokenizer,
    device=device,
    truncation=True,          # ensures long texts are truncated safely
    max_length=512,           # maximum length supported by RoBERTa
)

# === 4. Run sentiment prediction ===
tqdm.pandas(desc="Predicting Sentiment")

def safe_predict(text):
    try:
        if not isinstance(text, str) or text.strip() == "":
            return "unknown"
        result = sentiment_pipeline(text[:1000])[0]  # further safeguard for very long texts
        return result["label"]
    except Exception as e:
        print(f"⚠️ Skipped a row due to error: {e}")
        return "error"

df["predicted_sentiment"] = df[text_column].progress_apply(safe_predict)

# === 5. Save output ===
df.to_csv(output_file, index=False)
print(f"\n✅ Sentiment labeling complete! Results saved as '{output_file}'")
