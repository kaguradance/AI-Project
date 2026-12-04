import re
import json
import joblib
import unicodedata
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from bs4 import BeautifulSoup
import emoji

from pythainlp.tokenize import word_tokenize
from pythainlp.corpus import thai_stopwords

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from scipy.sparse import hstack

# ==========================================
# 1. Preprocessing (COPY FROM TRAIN — ห้ามแก้)
# ==========================================
thai_stops = set(thai_stopwords())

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

# ==========================================
# 2. Load TRAIN DATA (ไฟล์เดียวกับตอน train)
# ==========================================
print("📥 Loading train_sentiment.json ...")
with open("train_sentiment.json", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)
df["text"] = df["text"].fillna("").apply(clean_text)

X_text = df["text"]
y = df["sentiment"]

# ==========================================
# 3. SPLIT เหมือนตอน TRAIN MODEL เป๊ะ
# ==========================================

# train 70% + temp 30%
X_train_text, X_temp_text, y_train, y_temp = train_test_split(
    X_text,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# valid 15% + test 15%
X_valid_text, X_test_text, y_valid, y_test = train_test_split(
    X_temp_text,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("📊 Dataset split")
print("Train:", len(X_train_text))
print("Valid:", len(X_valid_text))
print("Test :", len(X_test_text))

# ==========================================
# 4. Load MODEL + VECTORIZER
# ==========================================
print("📦 Loading model bundle...")
bundle = joblib.load("sentiment_bundle4.pkl")

model = bundle["model"]
word_vec = bundle["word_vec"]
char_vec = bundle["char_vec"]

print("✅ Model loaded")

# ==========================================
# 4.5 Vectorize TRAIN + VALID (for overfit check)
# ==========================================
print("🔎 Vectorizing train & valid for overfitting check...")

# --- TRAIN ---
Xw_train = word_vec.transform(X_train_text)
Xc_train = char_vec.transform(X_train_text)
X_train = hstack([Xw_train, Xc_train])

# --- VALID ---
Xw_valid = word_vec.transform(X_valid_text)
Xc_valid = char_vec.transform(X_valid_text)
X_valid = hstack([Xw_valid, Xc_valid])

# ==========================================
# 5. Vectorize TEST SET ONLY (transform!)
# ==========================================
print("🔤 Vectorizing test set...")
Xw_test = word_vec.transform(X_test_text)
Xc_test = char_vec.transform(X_test_text)
X_test = hstack([Xw_test, Xc_test])

# ==========================================
# 6. Prediction
# ==========================================
print("🤖 Predicting...")
y_test_pred = model.predict(X_test)
# --- TRAIN & VALID PREDICTION ---
y_train_pred = model.predict(X_train)
y_valid_pred = model.predict(X_valid)

# ==========================================
# 7. Overfitting Evaluation
# ==========================================
train_acc = accuracy_score(y_train, y_train_pred)
valid_acc = accuracy_score(y_valid, y_valid_pred)
test_acc  = accuracy_score(y_test, y_test_pred)

print("\n📊 OVERFITTING CHECK")
print(f"Train Accuracy : {train_acc:.4f}")
print(f"Valid Accuracy : {valid_acc:.4f}")
print(f"Test  Accuracy : {test_acc:.4f}")

gap = train_acc - valid_acc
print(f"Train - Valid Gap : {gap:.4f}")

if gap > 0.08:
    print("⚠️ Model is likely OVERFITTING")
elif gap < 0:
    print("⚠️ Possible UNDERFITTING or data leakage")
else:
    print("✅ Model generalizes well")
# ==========================================
# 8. Confusion Matrix
# ==========================================
def plot_confusion_matrix(y_true, y_pred, labels, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.2f}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black")

    plt.tight_layout()
    plt.show()

plot_confusion_matrix(
    y_test,
    y_test_pred,
    labels=model.classes_,
    title="Normalized Confusion Matrix (Test Set)"
)