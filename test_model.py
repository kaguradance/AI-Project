# ============================================================
# CHECK SENTIMENT MODEL (70 / 15 / 15 SPLIT)
# ============================================================

import re
import json
import pandas as pd
import joblib
import unicodedata
import emoji

from bs4 import BeautifulSoup
from pythainlp.tokenize import word_tokenize
from pythainlp.corpus.common import thai_stopwords

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from scipy.sparse import hstack


# ============================================================
# 1. TEXT CLEANING (MUST MATCH TRAIN)
# ============================================================
thai_stops = thai_stopwords()

def clean_text(text):
    text = str(text)
    text = unicodedata.normalize("NFC", text)
    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    text = emoji.demojize(text)
    text = text.replace(":", " ")
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"photo via [a-zA-Z0-9 ]+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[^\u0E00-\u0E7Fa-zA-Z0-9 ]", " ", text)

    tokens = word_tokenize(text, engine="newmm", keep_whitespace=False)
    tokens = [w for w in tokens if w not in thai_stops and len(w) > 1]

    return " ".join(tokens)


# ============================================================
# 2. MAIN
# ============================================================
def main():
    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------
    print("📂 Loading train_sentiment.json ...")
    try:
        with open("train_sentiment.json", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("❌ train_sentiment.json not found")
        return

    df = pd.DataFrame(data)
    print("🧹 Cleaning text ...")
    df["text"] = df["text"].apply(clean_text)

    X_text = df["text"]
    y = df["sentiment"]

    # --------------------------------------------------------
    # Split 70 / 15 / 15
    # --------------------------------------------------------
    X_train_text, X_temp_text, y_train, y_temp = train_test_split(
        X_text,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    X_valid_text, X_test_text, y_valid, y_test = train_test_split(
        X_temp_text,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print("\n📊 Dataset split")
    print(f"Train : {len(X_train_text)}")
    print(f"Valid : {len(X_valid_text)}")
    print(f"Test  : {len(X_test_text)}")

    # --------------------------------------------------------
    # Load model & vectorizers
    # --------------------------------------------------------
    print("\n📦 Loading model & vectorizers ...")
    try:
        bundle = joblib.load("sentiment_bundle3.pkl")
        model = bundle["model"]
        word_vec = bundle["word_vec"]
        char_vec = bundle["char_vec"]
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # --------------------------------------------------------
    # Vectorization (TRANSFORM ONLY)
    # --------------------------------------------------------
    print("🔢 Vectorizing text ...")

    X_train = hstack([
        word_vec.transform(X_train_text),
        char_vec.transform(X_train_text)
    ])

    X_valid = hstack([
        word_vec.transform(X_valid_text),
        char_vec.transform(X_valid_text)
    ])

    X_test = hstack([
        word_vec.transform(X_test_text),
        char_vec.transform(X_test_text)
    ])

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------
    print("\n🔍 Evaluating model ...")

    y_train_pred = model.predict(X_train)
    y_valid_pred = model.predict(X_valid)
    y_test_pred  = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    valid_acc = accuracy_score(y_valid, y_valid_pred)
    test_acc  = accuracy_score(y_test, y_test_pred)

    print("\n" + "=" * 55)
    print("🎯 MODEL PERFORMANCE")
    print("=" * 55)
    print(f"Train Accuracy : {train_acc * 100:.2f}%")
    print(f"Valid Accuracy : {valid_acc * 100:.2f}%")
    print(f"Test  Accuracy : {test_acc  * 100:.2f}%")
    print("-" * 55)

    diff = train_acc - valid_acc
    print(f"Train - Valid Diff : {diff * 100:.2f}%")

    if diff > 0.10:
        print("⚠️  OVERFITTING")
    elif diff < -0.05:
        print("⚠️  UNDERFITTING / DATA LEAKAGE")
    else:
        print("✅ GOOD FIT")

    print("=" * 55)

    print("\n📊 Classification Report (TEST SET)\n")
    print(classification_report(y_test, y_test_pred))


# ============================================================
# 3. RUN
# ============================================================
if __name__ == "__main__":
    main()