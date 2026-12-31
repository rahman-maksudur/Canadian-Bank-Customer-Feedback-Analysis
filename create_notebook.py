# build_improved_notebook.py
# Run: python build_improved_notebook.py
# Requires: pip install nbformat

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from pathlib import Path

OUT_PATH = Path.cwd() / "financial-consumer-complaint-analysis_improved.ipynb"

nb = new_notebook()
cells = []

# 0. Title + Overview
cells.append(new_markdown_cell(
"""# Financial Consumer Complaint Analysis — Improved Notebook

This notebook is an improved and structured version of your original notebook, aligned with the project proposal.
It includes:
- clear sections (EDA, preprocessing, supervised and unsupervised modeling, hybrid analysis, evaluation, custom dataset testing),
- runnable, well-documented code blocks (spaCy lemmatization fallback, VADER sentiment auto-labeling, TF-IDF + Logistic Regression baseline, BERTopic and LDA outlines),
- suggestions and placeholders for fine-tuning transformers (BERT / DeBERTa) and class balancing.

**Note:** Some cells require external packages (spaCy, bertopic, transformers, gensim, nltk, imbalanced-learn). Install them before running those cells.
"""))

# 1. Data loading
cells.append(new_markdown_cell("## 1. Data Loading\nLoad the CFPB dataset (or your dataset). Replace file names/paths where necessary."))

cells.append(new_code_cell(
r"""# Data loading
import pandas as pd
from pathlib import Path

DATA_PATH = Path('/mnt/data')  # change as needed
CFPB_FILE = DATA_PATH / 'consumer_complaints.csv'   # adjust name
CUSTOM_FILE = DATA_PATH / 'canadian_bank_feedback.csv'  # adjust name

def load_dataframe(path):
    if path.exists():
        print(f'Loading {path} ...')
        try:
            return pd.read_csv(path)
        except Exception as e:
            print('Failed to read CSV:', e)
            return None
    else:
        print(f'File not found: {path}. Please update the file path.')
        return None

df = load_dataframe(CFPB_FILE)
custom = load_dataframe(CUSTOM_FILE)

# Quick shape
if df is not None:
    print('CFPB shape:', df.shape)
if custom is not None:
    print('Custom shape:', custom.shape)
"""))

# 2. EDA
cells.append(new_markdown_cell("## 2. Exploratory Data Analysis (EDA)\nQuick checks to understand columns, missingness and label candidates."))

cells.append(new_code_cell(
r"""# Quick EDA
if df is None:
    print('No main dataset loaded. Please load the CFPB dataset in previous cell.')
else:
    display(df.head(3))
    print('\nColumns:', df.columns.tolist())
    print('\nMissing value summary (top columns):')
    display(df.isna().sum().sort_values().head(20))
    print('\nSample value counts (if present):')
    for col in ['Product', 'Issue', 'Company', 'Company response to consumer', 'Date received', 'Submitted via']:
        if col in df.columns:
            print(f'\n--- {col} ---')
            print(df[col].value_counts().head(10))
    # detect potential narrative/text column
    text_candidates = [c for c in df.columns if any(k in c.lower() for k in ['narrative', 'complaint', 'consumer', 'review', 'text'])]
    print('\nDetected text column candidates:', text_candidates)
    # detect label candidates
    label_candidates = [c for c in df.columns if any(k in c.lower() for k in ['issue', 'product', 'company', 'response', 'resolution', 'status'])]
    print('Detected label column candidates:', label_candidates)
"""))

# 2.1 Keep narratives & log removals
cells.append(new_markdown_cell("### 2.1 Keep usable narratives (do not drop too early)\nWe keep rows with non-empty narratives that are reasonably long and log how many were removed."))

cells.append(new_code_cell(
r"""# Find text column heuristically
def find_text_column(df):
    for c in df.columns:
        lc = c.lower()
        if 'narrative' in lc or 'complaint' in lc or 'consumer' in lc or 'review' in lc or 'text' in lc:
            return c
    return None

text_col = find_text_column(df) if df is not None else None
print('Detected text column:', text_col)

if df is not None and text_col:
    before = len(df)
    df = df[df[text_col].notna()].copy()
    df[text_col] = df[text_col].astype(str)
    # keep reasonably informative texts only
    df = df[df[text_col].str.len() > 20].copy()
    after = len(df)
    print(f'Removed {before - after} rows without usable narratives (kept {after} rows).')
else:
    print('No text column detected or dataset missing. Update the detection logic if required.')
"""))

# 3. Preprocessing
cells.append(new_markdown_cell("## 3. Preprocessing\nCleaning, lowercasing and optional lemmatization with spaCy. Fallback to simple cleaning if spaCy isn't installed."))

cells.append(new_code_cell(
r"""# Preprocessing functions and spaCy lemmatization (optional)
import re

def simple_clean(text: str) -> str:
    text = text.replace('\n', ' ')
    text = re.sub(r'http\S+', '', text)           # remove urls
    text = re.sub(r'[^A-Za-z0-9\s]', ' ', text)   # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

def lemmatize_series(series, nlp=None, batch_size=64):
    if nlp is None:
        print('spaCy not loaded — using simple_clean only.')
        return series.map(lambda x: simple_clean(str(x)))
    texts = []
    for doc in nlp.pipe(series.astype(str).tolist(), batch_size=batch_size):
        tokens = [t.lemma_ for t in doc if t.is_alpha and not t.is_stop]
        texts.append(' '.join(tokens))
    return pd.Series(texts, index=series.index)

# Attempt to load spaCy model
try:
    import spacy
    # adjust model name if you have a different one; ensure it's installed
    nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
    print('spaCy model loaded.')
except Exception as e:
    nlp = None
    print('spaCy not available or model not installed:', e)

if df is not None and text_col:
    if 'clean_text' not in df.columns:
        df['clean_text'] = df[text_col].map(lambda x: simple_clean(str(x)))
        # Try lemmatization
        df['clean_text'] = lemmatize_series(df['clean_text'], nlp=nlp)
    print('Sample cleaned text:')
    display(df[['clean_text']].head(3))
else:
    print('Dataset or text column not ready. Run earlier cells.')
"""))

# 4. Sentiment auto-labeling
cells.append(new_markdown_cell("## 4. Sentiment Auto-Labeling (VADER)\nLightweight auto-labeling using NLTK's VADER. Optionally replace with a transformer-based sentiment model for better quality."))

cells.append(new_code_cell(
r"""# Sentiment labeling using NLTK VADER
# pip install nltk
# In an interactive environment run:
#   import nltk
#   nltk.download('vader_lexicon')

try:
    from nltk.sentiment import SentimentIntensityAnalyzer
    import nltk
    # try download silently if necessary
    try:
        nltk.data.find('sentiment/vader_lexicon.zip')
    except Exception:
        nltk.download('vader_lexicon')
    sia = SentimentIntensityAnalyzer()

    def sentiment_label(text):
        s = sia.polarity_scores(str(text))['compound']
        if s <= -0.05:
            return 'negative'
        elif s >= 0.05:
            return 'positive'
        else:
            return 'neutral'

    if df is not None and 'clean_text' in df.columns:
        df['sentiment_score'] = df['clean_text'].map(lambda x: sia.polarity_scores(str(x))['compound'])
        df['sentiment_label'] = df['sentiment_score'].map(lambda s: 'negative' if s <= -0.05 else ('positive' if s >= 0.05 else 'neutral'))
        display(df[['clean_text','sentiment_score','sentiment_label']].head())
    else:
        print('clean_text missing. Run preprocessing cell first.')
except Exception as e:
    print('VADER not available or NLTK download failed:', e)
"""))

# 5. Label detection & baseline supervised modeling
cells.append(new_markdown_cell("## 5. Supervised Modeling — Baseline (TF-IDF + Logistic Regression)\nTrain a quick baseline classifier. Use class_weight or oversampling to mitigate class imbalance."))

cells.append(new_code_cell(
r"""# Baseline classification example
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Heuristically pick a label column (common: 'Issue', 'Product')
label_col = None
for candidate in ['Issue', 'Product', 'issue', 'product', 'Company', 'company']:
    if candidate in df.columns:
        label_col = candidate
        break
print('Detected label column:', label_col)

if df is None or 'clean_text' not in df.columns or label_col is None:
    print('Missing required data for baseline. Ensure df, clean_text and label column exist.')
else:
    df[label_col] = df[label_col].astype(str)
    # Encode small number of classes only (if too many, consider grouping)
    class_counts = df[label_col].value_counts()
    print('Top label counts:\n', class_counts.head())

    X = df['clean_text']
    y = df[label_col]

    # Option: keep top-K frequent classes for a focused multiclass baseline
    TOP_K = 10
    top_labels = class_counts.head(TOP_K).index.tolist()
    df_small = df[df[label_col].isin(top_labels)].copy()
    print(f'Using top {TOP_K} labels for baseline. New shape:', df_small.shape)

    X = df_small['clean_text']
    y = df_small[label_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ('clf', LogisticRegression(max_iter=2000, class_weight='balanced', solver='saga'))
    ])

    print('Training baseline classifier...')
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    print('Baseline classification report:')
    print(classification_report(y_test, preds))
    # save pipeline for later cells
    import pickle
    PIPE_PATH = Path.cwd() / 'baseline_pipeline.pkl'
    with open(PIPE_PATH, 'wb') as f:
        pickle.dump(pipe, f)
    print('Saved baseline pipeline to', PIPE_PATH)
"""))

# 6. Unsupervised modeling: LDA + BERTopic
cells.append(new_markdown_cell("## 6. Unsupervised Modeling — Topic Discovery (LDA & BERTopic)\nLDA (bag-of-words) example and BERTopic outline (embedding-based)."))

cells.append(new_code_cell(
r"""# LDA (sklearn) example
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

if df is None or 'clean_text' not in df.columns:
    print('Dataset not ready. Run previous cells.')
else:
    count_vect = CountVectorizer(max_df=0.95, min_df=10, stop_words='english')
    docs = df['clean_text'].fillna('').tolist()
    X_counts = count_vect.fit_transform(docs)
    n_topics = 10
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    lda_fit = lda.fit(X_counts)
    words = count_vect.get_feature_names_out()
    print('Top words per LDA topic:')
    for idx, comp in enumerate(lda.components_):
        terms_in_comp = comp.argsort()[-10:][::-1]
        print(f'Topic {idx}:', ', '.join(words[i] for i in terms_in_comp))
"""))

cells.append(new_code_cell(
r"""# BERTopic outline (install bertopic and sentence-transformers)
# pip install bertopic sentence-transformers
try:
    from bertopic import BERTopic
    print('BERTopic available.')
    if df is not None and 'clean_text' in df.columns:
        topic_model = BERTopic(verbose=False)
        topics, probs = topic_model.fit_transform(df['clean_text'].astype(str).tolist())
        df['topic'] = topics
        print('BERTopic fitted; sample topic counts:')
        print(pd.Series(topics).value_counts().head(20))
        # Example visualizations (interactive):
        # topic_model.visualize_barchart(top_n_topics=10)
    else:
        print('Dataset not ready for BERTopic.')
except Exception as e:
    print('BERTopic not installed or failed to import:', e)
"""))

# 7. Hybrid analysis
cells.append(new_markdown_cell("## 7. Hybrid Analysis — Compare Supervised Labels vs. Topics\nCross-tab analysis to inspect alignment and mismatch rate between labeled categories and discovered topics."))

cells.append(new_code_cell(
r"""# Cross-tab between supervised labels and discovered topics
if 'topic' in df.columns and ('label_col' in globals() and label_col in df.columns):
    ct = pd.crosstab(df[label_col], df['topic'])
    display(ct.iloc[:20, :20])
else:
    print('Either topics or supervised labels missing. Run the supervised and BERTopic/LDA cells first.')
"""))

# 8. Evaluation utilities
cells.append(new_markdown_cell("## 8. Evaluation Utilities\nFunctions for classification metrics and topic coherence (requires gensim)."))

cells.append(new_code_cell(
r"""# Evaluation utilities
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

def print_clf_metrics(y_true, y_pred):
    print('Accuracy:', accuracy_score(y_true, y_pred))
    print('F1 (macro):', f1_score(y_true, y_pred, average='macro'))
    print('\nClassification report:')
    print(classification_report(y_true, y_pred))

def show_confusion(y_true, y_pred, labels=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print('Confusion matrix (rows=true, cols=pred):')
    print(cm)
    return cm

def compute_topic_coherence(topic_words, texts):
    try:
        from gensim.corpora import Dictionary
        from gensim.models.coherencemodel import CoherenceModel
        tokenized = [t.split() for t in texts]
        dct = Dictionary(tokenized)
        cm = CoherenceModel(topics=topic_words, texts=tokenized, dictionary=dct, coherence='c_v')
        return cm.get_coherence()
    except Exception as e:
        print('Gensim not available or coherence calculation failed:', e)
        return None
"""))

# 9. Apply to custom dataset
cells.append(new_markdown_cell("## 9. Apply Hybrid Pipeline to Custom Canadian Dataset\nPreprocess custom dataset, predict using baseline pipeline and assign topics (if BERTopic present). Save results."))

cells.append(new_code_cell(
r"""# Apply to custom dataset
if custom is None:
    print('No custom dataset loaded. Add your file to CUSTOM_FILE path and reload the notebook.')
else:
    # detect likely feedback column
    feedback_col = None
    for c in custom.columns:
        if any(k in c.lower() for k in ['feedback','review','comment','narrative','text']):
            feedback_col = c
            break
    print('Detected custom feedback column:', feedback_col)
    if not feedback_col:
        print('No obvious feedback column — please set feedback_col manually.')
    else:
        custom['clean_text'] = custom[feedback_col].astype(str).map(lambda x: x.replace('\n',' ').strip().lower())
        # optional lemmatization if spaCy available
        try:
            if 'nlp' in globals() and nlp is not None:
                custom['clean_text'] = [ ' '.join([t.lemma_ for t in doc if t.is_alpha and not t.is_stop]) for doc in nlp.pipe(custom['clean_text'].tolist(), batch_size=64) ]
        except Exception as e:
            print('SpaCy lemmatization on custom failed:', e)

        # Predict with baseline pipeline if saved earlier
        try:
            import pickle
            PIPE_PATH = Path.cwd() / 'baseline_pipeline.pkl'
            if PIPE_PATH.exists():
                with open(PIPE_PATH, 'rb') as f:
                    pipe = pickle.load(f)
                custom['pred_issue'] = pipe.predict(custom['clean_text'])
                print('Predicted issues for custom dataset using baseline pipeline.')
            else:
                print('Baseline pipeline not found at', PIPE_PATH)
        except Exception as e:
            print('Loading/prediction with pipeline failed:', e)

        # Assign topics if BERTopic model exists in workspace
        if 'topic_model' in globals():
            try:
                tps, pr = topic_model.transform(custom['clean_text'].astype(str).tolist())
                custom['topic'] = tps
                print('Assigned BERTopic topics to custom dataset.')
            except Exception as e:
                print('BERTopic transform failed:', e)

        # Save annotated custom dataset
        out_custom = Path.cwd() / 'custom_annotated_results.csv'
        custom.to_csv(out_custom, index=False)
        print('Saved custom results to', out_custom)
"""))

# 10. Transformer fine-tuning scaffold
cells.append(new_markdown_cell("## 10. Transformer Fine-Tuning (Scaffold)\nSkeleton code to fine-tune a transformer classifier with HuggingFace. Use GPU and adjust hyperparameters."))

cells.append(new_code_cell(
r"""# Transformer fine-tuning scaffold (HuggingFace)
# pip install transformers datasets accelerate evaluate
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
    from datasets import Dataset
    model_name = "distilbert-base-uncased"  # replace with desired model
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def prepare_hf_dataset(texts, labels, tokenizer, max_length=256):
        ds = Dataset.from_dict({'text': texts, 'label': labels})
        def tok(batch):
            return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=max_length)
        return ds.map(tok, batched=True)

    # Example usage (uncomment and run with appropriate data):
    # label_encoder = {v:k for k,v in enumerate(sorted(set(y_train)))}
    # y_train_enc = [label_encoder[l] for l in y_train]
    # hf_ds = prepare_hf_dataset(X_train.tolist(), y_train_enc, tokenizer)
    # model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(label_encoder))
    # training_args = TrainingArguments(output_dir='./hf_results', evaluation_strategy='epoch', per_device_train_batch_size=8, num_train_epochs=3)
    # trainer = Trainer(model=model, args=training_args, train_dataset=hf_ds)
    # trainer.train()

    print('Transformer scaffold ready. Replace placeholders and run training on a machine with GPU.')
except Exception as e:
    print('Transformers/datasets import failed or package not installed:', e)
"""))

# 11. Good practices & summary cell
cells.append(new_markdown_cell(
"""## 11. Conclusion & Next Steps

- Run the notebook cells in order from data loading → preprocessing → models → evaluation.
- Install necessary packages as prompted (spaCy, bertopic, sentence-transformers, transformers, datasets, nltk, gensim, imbalanced-learn).
- Fine-tune transformer models on a GPU.
- Consider:
  - balancing the dataset (oversampling/undersampling / class weights),
  - experimenting with top-K label selection or label grouping if label space is too large,
  - using DistilBERT/DeBERTa for better embeddings in BERTopic,
  - computing topic coherence (gensim) and performing manual inspection of topic-word lists.

If you'd like, I can:
- modify this notebook to directly merge your original code blocks into the new structure,
- or run small safe cells here (like short EDA or previews) if you paste sample data.
"""))

nb['cells'] = cells

# Write notebook file
try:
    nbformat.write(nb, OUT_PATH)
    print("Notebook written to:", OUT_PATH)
except Exception as e:
    print("Failed to write notebook:", e)
