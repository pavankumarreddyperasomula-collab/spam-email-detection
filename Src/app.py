import html
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocess import (  # clean_text is also needed so joblib can load the model
    clean_text, find_signals, URL_PATTERN, NUMBER_PATTERN, CURRENCY_PATTERN,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "spam_model.joblib"

SPAM_CUTOFF = 0.70    # at or above this: SPAM
REVIEW_CUTOFF = 0.40  # between this and SPAM_CUTOFF: NEEDS REVIEW

# One pattern that finds every signal, so we can highlight them in the message
COMBINED = re.compile(
    "(?P<url>" + URL_PATTERN.pattern + ")"
    + r"|(?P<caps>\b[A-Z]{3,}\b)"
    + "|(?P<cur>" + CURRENCY_PATTERN.pattern + ")"
    + "|(?P<num>" + NUMBER_PATTERN.pattern + ")"
    + r"|(?P<excl>!)"
)
COLORS = {
    "url": "#ffb3b3",
    "caps": "#d9b3ff",
    "cur": "#fff0a0",
    "num": "#ffd199",
    "excl": "#a8d4ff",
}


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"]


def highlight(text):
    parts = []
    last = 0
    for m in COMBINED.finditer(text):
        parts.append(html.escape(text[last:m.start()]))
        color = COLORS[m.lastgroup]
        parts.append(
            f'<span style="background:{color};color:#000;padding:1px 4px;'
            f'border-radius:4px">{html.escape(m.group())}</span>'
        )
        last = m.end()
    parts.append(html.escape(text[last:]))
    return '<div style="white-space:pre-wrap;line-height:1.8">' + "".join(parts) + "</div>"


def top_words(model, text, n=5):
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    if not hasattr(clf, "coef_"):  # only Logistic Regression has weights
        return [], []
    row = tfidf.transform([text]).tocoo()
    names = tfidf.get_feature_names_out()
    scores = row.data * clf.coef_[0][row.col]
    pairs = sorted(zip(names[row.col], scores), key=lambda p: p[1], reverse=True)
    spam_words = [(w, s) for w, s in pairs if s > 0][:n]
    ham_words = [(w, s) for w, s in reversed(pairs) if s < 0][:n]
    return spam_words, ham_words


def evidence_table(text):
    sig = find_signals(text)
    rows = []
    if sig["urls"]:
        rows.append(("Link", ", ".join(sig["urls"]), "urltoken",
                     "Spam often pushes people to click links"))
    if sig["numbers"]:
        rows.append(("Number", ", ".join(sig["numbers"]), "numtoken",
                     "Prizes, prices and phone numbers"))
    if sig["currency"]:
        rows.append(("Currency", " ".join(sig["currency"]), "currencytoken",
                     "Money talk"))
    if sig["caps_words"]:
        rows.append(("CAPS words", ", ".join(sig["caps_words"]), "capstoken",
                     "Spam tends to shout"))
    if sig["exclaim_count"]:
        rows.append(("Exclamation marks", str(sig["exclaim_count"]), "exclaimtoken",
                     "Urgency"))
    return pd.DataFrame(rows, columns=["Signal", "Found", "Model sees", "Why it matters"])


model = load_model()

st.title("Spam Message Classifier")
st.write("Paste an SMS or email and the model will tell you if it looks like spam.")

message = st.text_area("Message", height=150)

if st.button("Predict"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        with st.spinner("Analysing your message..."):
            spam_prob = float(model.predict_proba([message])[0][1])
            spam_words, ham_words = top_words(model, message)

        # 1. Result
        if spam_prob >= SPAM_CUTOFF:
            st.error(f"🚨 SPAM (spam probability {spam_prob:.1%})")
        elif spam_prob >= REVIEW_CUTOFF:
            st.warning(f"⚠️ NEEDS REVIEW: the model is unsure (spam probability {spam_prob:.1%})")
        else:
            st.success(f"✅ NOT SPAM (spam probability {spam_prob:.1%})")
        st.progress(spam_prob)

        # 2. Highlighted message
        st.subheader("Signals found in your message")
        st.markdown(highlight(message), unsafe_allow_html=True)
        st.caption("Red = link, orange = number, yellow = currency, "
                   "purple = CAPS word, blue = exclamation mark")

        # 3. Evidence table
        table = evidence_table(message)
        if table.empty:
            st.info("No links, numbers, currency symbols, CAPS words or '!' found.")
        else:
            st.table(table)

        # 4. Top words

        if spam_words or ham_words:
            st.subheader("Words that influenced the decision")
            if spam_words:
                st.write("Pushed toward **spam**: "
                         + ", ".join(f"`{w}`" for w, _ in spam_words))
            if ham_words:
                st.write("Pushed toward **not spam**: "
                         + ", ".join(f"`{w}`" for w, _ in ham_words))

        # 5. What the model actually sees
        with st.expander("What the model sees after cleaning"):
            st.code(clean_text(message))

        st.caption("These signals are evidence, not proof. Normal messages can also "
                   "contain links, numbers or '!'. The model weighs everything together.")