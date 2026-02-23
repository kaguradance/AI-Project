import re
import json
import pandas as pd
import joblib
import unicodedata
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from scipy.sparse import hstack

# ==========================================
# 1. ฟังก์ชันทำความสะอาดข้อความ (ต้องเหมือนตอน Train)
# ==========================================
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

def main():
    # ==========================================
    # 2. โหลดและเตรียมข้อมูล
    # ==========================================
    print("กำลังโหลดข้อมูล train_sentiment.json ...")
    try:
        with open("train_sentiment.json", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("❌ ไม่พบไฟล์ train_sentiment.json กรุณาตรวจสอบให้แน่ใจว่าไฟล์อยู่ในโฟลเดอร์เดียวกัน")
        return

    df = pd.DataFrame(data)
    print("กำลังคลีนข้อความ (Preprocessing) ...")
    df["text"] = df["text"].apply(clean_text)

    X_text = df["text"]
    y = df["sentiment"]

    # แบ่งข้อมูลด้วย random_state=42 เพื่อให้ได้ชุดข้อมูลเหมือนตอน Train พอดี
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.30, random_state=42, stratify=y
    )

    # ==========================================
    # 3. โหลดโมเดลและ Vectorizer ที่ Train ไว้แล้ว
    # ==========================================
    print("กำลังโหลดโมเดลและ Vectorizer ...")
    try:
        bundle = joblib.load("sentiment_bundle3.pkl")
        model = bundle["model"]
        word_vec = bundle["word_vec"]
        char_vec = bundle["char_vec"]
    except Exception as e:
        print(f"❌ เกิดข้อผิดพลาดในการโหลดโมเดล: {e}")
        return

    # ==========================================
    # 4. แปลงข้อความเป็นตัวเลข (Vectorization)
    # ==========================================
    print("กำลังแปลงข้อความเป็นเวกเตอร์ ...")
    # สังเกตว่าเราใช้ .transform() ทั้งคู่ เพราะเราจะไม่ Train vectorizer ใหม่
    Xw_train = word_vec.transform(X_train_text)
    Xc_train = char_vec.transform(X_train_text)
    
    Xw_test = word_vec.transform(X_test_text)
    Xc_test = char_vec.transform(X_test_text)

    X_train = hstack([Xw_train, Xc_train])
    X_test = hstack([Xw_test, Xc_test])

    # ==========================================
    # 5. ทายผลและตรวจสอบ Overfit
    # ==========================================
    print("กำลังทายผลเพื่อตรวจสอบ Overfitting ...\n")
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    print("=" * 50)
    print("🎯 ผลการประเมินโมเดล (MODEL EVALUATION)")
    print("=" * 50)
    print(f"ความแม่นยำชุดฝึกสอน (Train Accuracy): {train_acc * 100:.2f}%")
    print(f"ความแม่นยำชุดทดสอบ (Test Accuracy) : {test_acc * 100:.2f}%")
    
    diff = train_acc - test_acc
    print(f"ความห่าง (Difference)             : {diff * 100:.2f}%")
    print("-" * 50)

    # วิเคราะห์ผล
    if diff > 0.10: # หาก Train แม่นกว่า Test เกิน 10%
        print("⚠️ ข้อสรุป: โมเดลมีแนวโน้มที่จะ OVERFIT (จำข้อสอบเก่ง แต่เจอข้อมูลใหม่แล้วทำได้ไม่ดีเท่า)")
        print("   -> คำแนะนำ: ลองลด max_features, ปรับ Regularization (เช่น ค่า C ใน LinearSVC), หรือเพิ่ม Dropout/ลด layer ใน MLP")
    elif diff < -0.05:
        print("⚠️ ข้อสรุป: โมเดลมีแนวโน้ม UNDERFIT หรืออาจเกิด Data Leakage")
    else:
        print("✅ ข้อสรุป: โมเดลอยู่ในเกณฑ์ GOOD FIT (จำแนกข้อมูลใหม่ได้ใกล้เคียงกับข้อมูลที่ใช้ฝึก)")

    print("=" * 50)
    print("\n📊 Classification Report (สำหรับชุดข้อมูลทดสอบ / Test Set):")
    print(classification_report(y_test, y_test_pred))

if __name__ == "__main__":
    main()