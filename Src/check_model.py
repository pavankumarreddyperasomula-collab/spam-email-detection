import joblib
from preprocess import clean_text  # needed so joblib can load the model

bundle = joblib.load("models/spam_model.joblib")
model = bundle["model"]
threshold = bundle["threshold"]

tests = [
    "WINNER!! Claim your £1000 prize now at http://win.com",
    "Hey, are we still meeting at 5 for dinner?",
]
for t in tests:
    prob = model.predict_proba([t])[0][1]
    label = "SPAM" if prob >= threshold else "NOT SPAM"
    print(f"{label} ({prob:.1%}) | {t}")