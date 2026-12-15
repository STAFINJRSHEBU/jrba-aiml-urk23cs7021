import re
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25, stratify=df["category"], random_state=42
    )
    model = build_text_model().fit(X_train, y_train)
    prediction = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, prediction), 3),
        "macro_f1": round(f1_score(y_test, prediction, average="macro"), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted (Gemini), checked by me.
def top_words(model, category, n=5):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["nb"]
    category_index = list(classifier.classes_).index(category)
    feature_names = vectorizer.get_feature_names_out()
    scores = classifier.feature_log_prob_[category_index]
    ranked = sorted(zip(feature_names, scores), key=lambda item: (-item[1], item[0]))
    return [word for word, _ in ranked[:n]]


# AI-assisted (Gemini), checked by me.
def predict_ticket(model, text, min_confidence=0.5):
    probabilities = model.predict_proba([text])[0]
    category_index = probabilities.argmax()
    category = str(model.classes_[category_index])
    probability = round(float(probabilities[category_index]), 2)
    if probability < min_confidence:
        category = "needs_human"
    return category, probability


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1
    text = " ".join(args)
    df = pd.read_csv("data/tickets.csv")
    model = build_text_model().fit(df["text"], df["category"])
    category, probability = predict_ticket(model, text)
    if category == "needs_human":
        print("needs_human ({:.2f}) - send to a support agent".format(probability))
    else:
        print("{} ({:.2f})".format(category, probability))
    return 0


if __name__ == "__main__":
    sys.exit(main())
