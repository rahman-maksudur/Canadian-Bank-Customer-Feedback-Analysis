# Canadian Bank Customer Feedback Analysis

A Python-based project for collecting and analyzing customer feedback about Canadian banks. It combines **sentiment classification** (positive, neutral, negative), **zero-shot feedback topic classification**, and an exploratory notebook covering additional NLP approaches.

The repository includes the Python scripts and three CSV datasets. The CSV files provided here each contain **868 feedback records**.

## What this project does

1. **Collect feedback** about RBC, TD Bank, Scotiabank, BMO, and CIBC from configured online sources.
2. **Classify sentiment** using a pretrained RoBERTa sentiment model.
3. **Assign feedback topics** using a pretrained DeBERTa zero-shot classifier and four predefined categories.
4. **Explore alternative NLP methods** through a generated Jupyter notebook.
5. **Run inference with a separately fine-tuned model** if its saved model files are available locally.


## Repository contents

| File | Purpose |
| --- | --- |
| `dataset_builder.py` | Collects feedback from Reddit, Twitter/X, Google Play and configured webpages; optionally assigns sentiment labels; saves the base CSV. |
| `canadian_bank_feedback.csv` | Base dataset: feedback text and existing sentiment label. |
| `auto_label.py` | Predicts sentiment for the base dataset using `cardiffnlp/twitter-roberta-base-sentiment-latest`. |
| `customer_feedback_labeled.csv` | Base data plus the `predicted_sentiment` column. |
| `topic_labelling.py` | Classifies each feedback text into one of four predefined topics using `microsoft/deberta-large-mnli`. |
| `classified_feedbacks_with_topic.csv` | Base data plus the `predicted_label` topic column. |
| `create_notebook.py` | Generates `financial-consumer-complaint-analysis_improved.ipynb`, a notebook with EDA, preprocessing and NLP experiment templates. |
| `unsupervised_predict.py` | Runs predictions using an **existing, locally saved fine-tuned sequence classifier**; writes `custom_predictions_final.csv`. Despite its name, this is not unsupervised training. |

## Dataset overview

All three supplied CSV files have **868 rows**, with no missing values in their included columns.

| Dataset | Columns |
| --- | --- |
| `canadian_bank_feedback.csv` | `feedback`, `sentiment` |
| `customer_feedback_labeled.csv` | `feedback`, `sentiment`, `predicted_sentiment` |
| `classified_feedbacks_with_topic.csv` | `feedback`, `sentiment`, `predicted_label` |

**Existing sentiment labels in the base dataset:**

- Negative: **441**
- Neutral: **254**
- Positive: **173**

**Predicted topics in the supplied topic-classified CSV:**

- Bank account or service: **621**
- Money transfer, virtual currency, or money service: **235**
- Credit card or prepaid card: **9**
- Checking or savings account: **3**

These are **descriptive counts from the provided files**, not model accuracy or performance scores. Topic labels are model predictions, not independently verified categories.

## Getting started

### 1. Prerequisites

- Python 3.10+ recommended

Clone the repository and open a terminal in its root directory:

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the packages needed for the two main classification scripts:

```bash
python -m pip install pandas torch transformers tqdm accelerate
```

Package versions are not pinned in the provided project. If an API changes, use mutually compatible versions of PyTorch and Transformers.

### 2. Run sentiment classification

Make sure `canadian_bank_feedback.csv` is in the current working directory, then run:

```bash
python auto_label.py
```

**Output:** `customer_feedback_labeled.csv`, including `predicted_sentiment`.

The script uses a pretrained sentiment model, processes each non-empty review, and chooses a GPU if one is available. It truncates long input and records `error` if prediction fails for a row.

### 3. Run topic classification

```bash
python topic_labelling.py
```

**Output:** `classified_feedbacks_with_topic.csv`, including `predicted_label`.

The zero-shot model selects the highest-ranked label from:

1. `checking or savings account`
2. `credit card or prepaid card`
3. `money transfer, virtual currency, or money service`
4. `bank account or service`

The default batch size is 32. Lower `batch_size` in the script if you encounter memory issues. These are **predefined candidate labels**, not topics automatically discovered from the corpus.

### 4. Generate the analysis notebook (optional)

Install the notebook-generation dependency:

```bash
python -m pip install nbformat
python create_notebook.py
```

This creates `financial-consumer-complaint-analysis_improved.ipynb` in the current directory. Open it in JupyterLab, Jupyter Notebook, or VS Code.

The generated notebook includes exploratory data analysis, text preprocessing, VADER sentiment labeling, TF-IDF with logistic regression, LDA/BERTopic exploration, evaluation helpers, hybrid analysis and transformer fine-tuning scaffolding. **It is an experimental template**, not a fully trained or validated end-to-end pipeline. Individual cells may require extra packages and data-path changes; some refer to an external CFPB dataset rather than the supplied Canadian bank CSV.

## Optional scripts

### Build a fresh dataset

`dataset_builder.py` attempts to collect feedback from Reddit, Twitter/X, Google Play and webpages, then writes `canadian_bank_feedback.csv`.

Additional dependencies:

```bash
python -m pip install pandas praw snscrape google-play-scraper requests beautifulsoup4 transformers torch tqdm certifi
```

Before running:

- Review and configure the Reddit API credentials and other source settings in the script.
- Check that the target sources and scraping libraries are accessible and comply with applicable terms and privacy requirements.
- Adjust the requested record counts and `BANK_KEYWORDS` if needed.
- Set `AUTO_LABEL = False` if you want to skip automatic sentiment labeling.
- **Back up the provided CSV first:** the script writes to the same `canadian_bank_feedback.csv` filename.

```bash
python dataset_builder.py
```

Collection results can vary with source availability, credentials and rate limits. The supplied 868-row dataset is not guaranteed to be recreated exactly.

### Predict using a separately trained classifier

`unsupervised_predict.py` loads a fine-tuned sequence-classification model from `MODEL_DIR`, predicts on `canadian_bank_feedback.csv`, plots the predicted-label distribution, and writes `custom_predictions_final.csv`. It also attempts multiclass ROC plots **only when a suitable `label` column exists**.

**Required manual setup:**

1. Edit `MODEL_DIR` to point to the actual saved model directory. The included value is a machine-specific Windows path and will not work on other machines.
2. Ensure the directory contains a compatible saved model and tokenizer. An optional `label_map.json` maps numeric IDs to label names.
3. Adjust `CUSTOM_DATA_PATH`, `TEXT_COL`, and `LABEL_COL` if needed.
4. Install the extra dependencies:

```bash
python -m pip install pandas numpy torch transformers accelerate scikit-learn matplotlib
python unsupervised_predict.py
```

The provided base CSV has `sentiment`, **not** `label`; the script's default `LABEL_COL = "label"` therefore does not enable evaluation on this file. Change it only if the available labels genuinely correspond to the trained model's output classes. **The fine-tuned model files are not included** in the supplied project, so this script cannot run as-is.

## Workflow at a glance

```text
Optional fresh collection:
dataset_builder.py
    -> canadian_bank_feedback.csv

From the supplied base CSV:
canadian_bank_feedback.csv
    |-- auto_label.py ------> customer_feedback_labeled.csv
    |-- topic_labelling.py -> classified_feedbacks_with_topic.csv
    `-- unsupervised_predict.py -> custom_predictions_final.csv
         (requires an external fine-tuned model)

create_notebook.py -> financial-consumer-complaint-analysis_improved.ipynb
```

The sentiment and topic scripts run **independently** on the base CSV; the topic output does not automatically include the `predicted_sentiment` column.

## Limitations and responsible use

- Automated labels can be wrong. Review representative predictions before using them for business decisions.
- The dataset contains customer feedback, not a representative sample of all Canadian banking customers.
- The current scripts do not provide a documented train/test benchmark or validated accuracy score.
- Fresh scraping requires source-specific setup and may fail as websites or APIs change.
- Long text may be truncated during model inference.
- Before publicly distributing scraped reviews, check licensing, platform terms and personal-information handling. Avoid publishing personal identifiers.

## License

Copyright `[2026]` `[Maksudur Rahman]`

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.