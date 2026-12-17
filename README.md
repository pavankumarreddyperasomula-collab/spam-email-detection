# Spam Message Classifier

A machine learning tool that classifies SMS or email text as **Spam** or **Not Spam (Ham)**, with a Streamlit web app that shows *why* a message was flagged.

## Features

- Text preprocessing pipeline built with NLTK
- TF-IDF features with Logistic Regression and Naive Bayes, compared side by side
- Metrics: accuracy, precision, recall, F1-score, and confusion matrices
- Streamlit app with a colour-coded result and a confidence bar
- Explainability: highlighted signals (links, numbers, currency, CAPS, `!`), an evidence table, and the words that influenced the decision
- A "Needs review" band for messages the model is unsure about

## Dataset

[SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (UCI / Kaggle).

- 5,572 labelled messages originally; **5,169 after removing 403 duplicates**
- 87.4% Not Spam, 12.6% Spam
- Split 80% train (4,135) / 20% test (1,034), stratified so both parts keep the same spam ratio

Duplicates were removed so the same message cannot appear in both train and test, which would inflate the scores.

## Preprocessing

Implemented in `src/preprocess.py` (`clean_text`):

1. Record style signals (ALL CAPS words, `!`) before lowercasing, because lowercasing would erase them
2. Lowercase and strip HTML tags
3. Replace URLs, currency symbols and numbers with placeholder tokens (`urltoken`, `currencytoken`, `numtoken`) instead of deleting them, since they are strong spam signals
4. Remove special characters
5. Tokenise, remove stop words, and lemmatise (NLTK)
6. Add `capstoken` / `exclaimtoken` back if those signals were present
7. TF-IDF vectorisation (`min_df=2`, `sublinear_tf=True`)

The cleaning, TF-IDF and model are chained in a scikit-learn `Pipeline`, so training and the app apply exactly the same steps.

## Models and results

Both models use the same pipeline. Logistic Regression uses `class_weight="balanced"` because spam is the minority class.

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1 (Spam) |
|---|---|---|---|---|
| **Logistic Regression** | 0.979 | 0.881 | 0.962 | 0.920 |
| Naive Bayes | 0.976 | 0.982 | 0.824 | 0.896 |

Evaluated on the held-out test set (1,034 messages) at a 0.5 cutoff.

**Chosen model: Logistic Regression** (best F1). It catches almost all spam but flags some normal messages; Naive Bayes makes fewer false alarms but misses more spam. Which is better depends on whether a missed spam or a wrongly flagged message costs more.

Confusion matrices: see `screenshots/` (TODO: add your two images).

## The web app

`src/app.py` is a Streamlit app. Paste a message and click **Predict**:

- 🚨 **Spam** at 70% spam probability or higher
- ⚠️ **Needs review** between 40% and 70%
- ✅ **Not spam** below 40%

The app also highlights the signals found in the message and lists the words that pushed the score toward spam or not spam.

*(TODO: add a screenshot, e.g. `![App screenshot](screenshots/app.png)`)*

> The app's 40% / 70% bands are for display. The metrics above were measured at a 0.5 cutoff.

## How to run

```bash
# 1. Clone and enter the project
git clone https://github.com/pavankumarreddyperasomula-collab/spam-email-detection.git
cd spam-email-detection

# 2. Create a virtual environment and install requirements
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 3. Download spam.csv from Kaggle (link above) and put it in data/
# 4. Train the model (creates models/spam_model.joblib and reports/)
python src/train.py

# 5. Start the app
streamlit run src/app.py
```

The dataset and trained model are not stored in the repository, so you must download the data and run `train.py` first.

## Project structure

```
src/
├── preprocess.py    # text cleaning and signal detection
├── train.py         # training, comparison and evaluation
├── app.py           # Streamlit web app
├── explore.py       # quick data exploration
└── check_model.py   # sanity check for the saved model
```

## Limitations

- **Trained on SMS only.** Long, formal emails (HTML, signatures, newsletters) look different, and the model is less reliable on them. For example, a genuine recruitment email with a link, phone number and salary scored about 63% spam, which is why the "Needs review" band exists.
- Links, numbers and `!` are evidence, not proof. Normal messages contain them too.
- The test set is small (131 spam messages), so scores can shift with a different split.
- Spam changes over time, and the model would need retraining on newer data.

## Future work

- Train on an email dataset (Enron or SpamAssassin) or combine it with SMS
- Fine-tune DistilBERT and compare it with the baseline
- Tune the decision threshold for fewer false alarms
- Batch CSV upload
- Gmail / Outlook integration

## Tech stack

Python, pandas, scikit-learn, NLTK, joblib, matplotlib, Streamlit