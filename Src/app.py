from pathlib import Path

import joblib
import streamlit as st

from preprocess import clean_text  # noqa: F401  (needed so joblib can load the model)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "spam_model.joblib"


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["threshold"]


model, threshold = load_model()

st.title("Spam Message Classifier")
st.write("Paste an SMS or email and the model will tell you if it looks like spam.")

message = st.text_area("Message", height=150)
if st.button("Predict"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        spam_prob = float(model.predict_proba([message])[0][1])
        if spam_prob >= threshold:
            st.error(f"🚨 SPAM (spam probability {spam_prob:.1%})")
        else:
            st.success(f"✅ NOT SPAM (spam probability {spam_prob:.1%})")
        st.progress(spam_prob)