import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

HTML_PATTERN = re.compile(r"<.*?>")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
CURRENCY_PATTERN = re.compile(r"[£$€₹]")
NUMBER_PATTERN = re.compile(r"\d+")
SPECIAL_PATTERN = re.compile(r"[^a-z\s]")


def clean_text(text):
    # 1. Remember style signals before lowercasing destroys them
    has_caps = len(re.findall(r"\b[A-Z]{3,}\b", text)) > 0
    has_exclaim = "!" in text

    # 2. Lowercase and replace noisy items with placeholder words
    text = text.lower()
    text = HTML_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" urltoken ", text)
    text = CURRENCY_PATTERN.sub(" currencytoken ", text)
    text = NUMBER_PATTERN.sub(" numtoken ", text)
    text = SPECIAL_PATTERN.sub(" ", text)

    # 3. Split into words, remove stop words, reduce words to root form
    tokens = wordpunct_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS]
    tokens = [LEMMATIZER.lemmatize(LEMMATIZER.lemmatize(t), pos="v") for t in tokens]

    # 4. Add the style signals back as words
    if has_caps:
        tokens.append("capstoken")
    if has_exclaim:
        tokens.append("exclaimtoken")

    return " ".join(tokens)


def find_signals(text):
    return {
        "urls": URL_PATTERN.findall(text),
        "numbers": NUMBER_PATTERN.findall(text),
        "currency": CURRENCY_PATTERN.findall(text),
        "caps_words": re.findall(r"\b[A-Z]{3,}\b", text),
        "exclaim_count": text.count("!"),
    }


if __name__ == "__main__":
    sample = "WINNER!! Claim your £1000 prize now at http://win.com"
    print(clean_text(sample))
    print(find_signals(sample))
