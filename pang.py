import json
import pandas as pd
import re
import html
import joblib
import numpy as np
from pythainlp.tokenize import word_tokenize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import MinMaxScaler

# ==========================================
# 1. Custom Feature Extractor (ส่วนสร้างสรรค์: ดึงค่า Emoji และสัญลักษณ์)
# ==========================================
class HandcraftedFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self):
        # นิยาม Emoji ที่เจอบ่อย (เพิ่มลดได้ตามใจชอบ)
        self.pos_emojis = set(['😂', '🤣', '😍', '🥰', '😘', '😊', '😁', '👍', '❤', '💖', '🎉', '👏', '🙏'])
        self.neg_emojis = set(['😭', '😢', '😡', '😠', '🤬', '👎', '💔', '🙄', '😤', 'เบื่อ', 'เศร้า', 'แย่'])
        
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        features = []
        for text in X:
            if not isinstance(text, str):
                features.append([0, 0, 0, 0])
                continue
                
            # 1. นับ Emoji บวก/ลบ
            pos_count = sum(1 for char in text if char in self.pos_emojis)
            neg_count = sum(1 for char in text if char in self.neg_emojis)

            repeat_char = len(re.findall(r'(.)\1{2,}', text))
            repeat_word = len(re.findall(r'\b(\w+)\s+\1\b', text))
            
            # 2. นับเครื่องหมายตกใจ/คำถาม (บ่งบอกความรุนแรงของอารมณ์)
            exclamation_count = text.count('!')
            question_count = text.count('?')
            
            # 3. ความยาวข้อความ (บางทีบ่นยาวๆ = ลบ, สั้นๆ = บวก)
            length = len(text)
            
            features.append([pos_count, neg_count, exclamation_count, length, repeat_char,
    repeat_word])
            
        # ใช้ MinMaxScaler ปรับค่าให้อยู่ช่วง 0-1 เพื่อไม่ให้ค่ามันกระโดดไปกวน TF-IDF
        scaler = MinMaxScaler()
        return scaler.fit_transform(np.array(features))

# ==========================================
# 2. Cleaning & Processing
# ==========================================
def clean_text_for_tfidf(text):
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r'<[^>]*>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    # ลบ Emoji ออกจากส่วน Text เพราะเราดึงไปใช้ใน Feature แยกแล้ว
    text = re.sub(r'[^\u0E00-\u0E7Fa-zA-Z0-9\s]', ' ', text) 
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def process_thai_text(text):
    text = clean_text_for_tfidf(text)
    words = word_tokenize(text, engine='newmm', keep_whitespace=False)
    words = [w for w in words if len(w) > 1]
    return " ".join(words)

def identity_tokenizer(text):
    return text.split()

# ==========================================
# 3. Load Data
# ==========================================
print("Loading data...")
with open('train_sentiment.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

df_text = pd.DataFrame.from_dict(data['text'], orient='index', columns=['text'])
df_label = pd.DataFrame.from_dict(data['sentiment'], orient='index', columns=['sentiment'])
df = df_text.join(df_label).dropna()

# เก็บ Text ดิบไว้ใช้ดึง Emoji (df['text'])
# เก็บ Text ที่ Process แล้วไว้ทำ TF-IDF (df['processed_text'])
print("Preprocessing...")
df['processed_text'] = df['text'].apply(process_thai_text)
df = df[df['processed_text'] != ""]

# Split Data (ส่งทั้งก้อนไป เดี๋ยว Pipeline เลือกเอง)
# เราต้องการส่ง 'text' ดิบๆ เข้าไปใน Pipeline แต่ Pipeline ของ sklearn รับได้แค่ 1 column
# เราจึงต้องเลือกส่ง 'text' ดิบเข้าไป แล้วให้ TF-IDF cleaning ข้างในเองอีกที หรือส่ง processed
# เพื่อความง่ายและสร้างสรรค์: เราจะสร้าง FeatureUnion ที่รับ 'text' ดิบ
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['sentiment'], test_size=0.15, random_state=42)

# ==========================================
# 4. Building Creative Pipeline
# ==========================================
# ส่วนจัดการ Text สำหรับ TF-IDF (ต้อง clean ในนี้)
class TextSelector(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        return [process_thai_text(t) for t in X]

# รวมร่าง Features: (TF-IDF คำ) + (TF-IDF ตัวอักษร) + (Emoji/Symbol Counts)
combined_features = FeatureUnion([
    # 1. TF-IDF ระดับคำ (Word N-grams)
    ("word_tfidf", Pipeline([
        ('selector', TextSelector()),
        ('tfidf', TfidfVectorizer(tokenizer=identity_tokenizer, ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True))
    ])),
    
    # 2. TF-IDF ระดับตัวอักษร (Char N-grams) จับคำผิด/คำวัยรุ่น
    ("char_tfidf", Pipeline([
        ('selector', TextSelector()),
        ('tfidf', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=5, max_df=0.9, sublinear_tf=True))
    ])),
    
    # 3. Handcrafted Features (Emoji & Symbols) -> ส่วนสร้างสรรค์ ⭐
    ("handcrafted", HandcraftedFeatureExtractor())
])

# ใช้ Stacking Classifier (ซับซ้อนกว่า Voting)
# Level 0: SVM, Naive Bayes
# Level 1 (Final): Logistic Regression ตัดสินใจจากความเห็นของ Level 0
estimators = [
    ('svm', CalibratedClassifierCV(
        LinearSVC(C=1.0, dual=False), cv=3
    )),
    ('nb', MultinomialNB(alpha=0.5)),
    ('lr_base', LogisticRegression(
        max_iter=1000,
        C=0.7,
        class_weight="balanced"
    ))
]


final_estimator = LogisticRegression(
    solver='lbfgs',   # ✅ รองรับ multiclass
    max_iter=1500,
    C=3.0,
    # class_weight={
    #     0: 1.0,   # negative
    #     1: 1.2,   # neutral ⭐
    #     2: 1.0    # positive
    # }
)

stacking_clf = StackingClassifier(
    estimators=estimators,
    final_estimator=final_estimator,
    cv=5, 
    stack_method="predict_proba" # ⭐ สำคัญมาก
)

creative_pipeline = Pipeline([
    ('features', combined_features),
    ('classifier', stacking_clf)
])

# ==========================================
# 5. Train & Eval
# ==========================================
print("Training Creative Model... (อาจใช้เวลา 2-3 นาที)")
creative_pipeline.fit(X_train, y_train)

print("Evaluating...")
y_pred = creative_pipeline.predict(X_test)

print("\n=== Classification Report (Creative Mode) ===")
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# Save
joblib.dump(creative_pipeline, 'creative_sentiment_model.pkl')
print("Saved!")