import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay,
)

from preprocess import clean_text

DATA_PATH = "data/spam.csv"
MODEL_PATH = "models/spam_model.joblib"
RANDOM_STATE = 42

def load_data(path):
    df = pd.read_csv(path, encoding="latin-1", usecols=[0, 1])
    df.columns = ["label", "text"]
    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    before = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate messages")
    print("Class balance:")
    print(df["label"].value_counts(normalize=True))
    return df

def build_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, min_df=2, sublinear_tf=True)),
        ("clf", classifier),
    ])

def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)

    print(f"\n===== {name} =====")
    print(classification_report(
        y_test, preds, target_names=["Not Spam", "Spam"], digits=3
    ))

    ConfusionMatrixDisplay.from_predictions(
        y_test, preds, display_labels=["Not Spam", "Spam"]
    )
    plt.title(f"Confusion matrix: {name}")
    plt.savefig(f"reports/confusion_matrix_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
    }

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=0.2, stratify=df["label"], random_state=RANDOM_STATE,
    )
    print(f"\nTrain: {len(X_train)} messages, Test: {len(X_test)} messages")

    models = {
        "LogisticRegression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "NaiveBayes": MultinomialNB(),
    }

    results = []
    trained = {}
    for name, classifier in models.items():
        pipe = build_pipeline(classifier)
        pipe.fit(X_train, y_train)
        trained[name] = pipe
        results.append(evaluate(name, pipe, X_test, y_test))

    table = pd.DataFrame(results).round(3)
    print("\n===== Comparison =====")
    print(table.to_string(index=False))

    best_name = table.sort_values("f1", ascending=False).iloc[0]["model"]
    best_model = trained[best_name]
    print(f"\nBest model by F1: {best_name}")

    preds = best_model.predict(X_test)
    wrong = preds != y_test.values
    print(f"\n{wrong.sum()} misclassified messages:")
    for text, true in zip(X_test[wrong], y_test[wrong]):
        print(f"  true={true} | {text[:100]}")

    joblib.dump({"model": best_model, "threshold": 0.5}, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()