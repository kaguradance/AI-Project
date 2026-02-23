import re
import json
import pandas as pd
import joblib
import unicodedata
from bs4 import BeautifulSoup

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from scipy.sparse import hstack

# ---------------------------
# Preprocessing
# ---------------------------
def clean_text(text):
    text = str(text)
    text = unicodedata.normalize("NFC", text)
    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"photo via [a-zA-Z0-9 ]+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[^\u0E00-\u0E7Fa-zA-Z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

# ---------------------------
# Load Data
# ---------------------------
print("📥 Loading data...")
with open("train_sentiment.json", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)
df["text"] = df["text"].fillna("").apply(clean_text)

X_text = df["text"]
y = df["sentiment"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# ---------------------------
# Vectorization
# ---------------------------
print("🔤 Vectorizing text...")

word_vec = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=35000,
    sublinear_tf=True
)

char_vec = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    max_features=15000
)

Xw_train = word_vec.fit_transform(X_train_text)
Xc_train = char_vec.fit_transform(X_train_text)
X_train = hstack([Xw_train, Xc_train])

Xw_test = word_vec.transform(X_test_text)
Xc_test = char_vec.transform(X_test_text)
X_test = hstack([Xw_test, Xc_test])

print(f"✅ Feature shape: {X_train.shape}")

# ---------------------------
# Models
# ---------------------------
print("🤖 Initializing models...")

svm = LinearSVC(
    C=2.0,                 # 🔥 แรงขึ้น
    class_weight="balanced",
    random_state=42
)

lr = LogisticRegression(
    C=2.0,
    max_iter=1500,
    class_weight="balanced",
    n_jobs=-1,
    verbose=1              # 🖨️ print process
)

mlp = MLPClassifier(
    hidden_layer_sizes=(128,),
    max_iter=200,
    early_stopping=True,
    n_iter_no_change=10,
    random_state=42,
    verbose=True           # 🖨️ print epoch
)

stack_model = StackingClassifier(
    estimators=[
        ("svm", svm),
        ("lr", lr),
        ("mlp", mlp)
    ],
    final_estimator=LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    cv=2,
    stack_method="decision_function",  # 🔥 สำคัญมาก
    n_jobs=-1
)

# ---------------------------
# Training
# ---------------------------
print("🚀 Training stacking model...")
stack_model.fit(X_train, y_train)

# ---------------------------
# Evaluation
# ---------------------------
print("📊 Evaluating...")
y_pred = stack_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ---------------------------
# Save
# ---------------------------
joblib.dump({
    "model": stack_model,
    "word_vec": word_vec,
    "char_vec": char_vec
}, "sentiment_bundle2.pkl")

print("✅ Training completed and model saved")