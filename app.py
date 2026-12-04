# uv run streamlit run app.py
import streamlit as st
import joblib
import json
import re
import unicodedata
import emoji
import pandas as pd
from bs4 import BeautifulSoup
from scipy.sparse import hstack

from pythainlp.tokenize import word_tokenize
from pythainlp.corpus import thai_stopwords

# ==========================================
# 1. Preprocessing (ต้องเหมือนตอนเทรน)
# ==========================================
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
# ==========================================
# 2. Load Model Bundle
# ==========================================
@st.cache_resource
def load_model():
    bundle = joblib.load("sentiment_bundle4.pkl")
    model = bundle["model"]
    word_vec = bundle["word_vec"]
    char_vec = bundle["char_vec"]
    return model, word_vec, char_vec

try:
    model, word_vec, char_vec = load_model()
    st.success("✅ โหลดโมเดลสำเร็จ")
except Exception as e:
    st.error(f"❌ โหลดโมเดลไม่สำเร็จ: {e}")
    st.stop()

# ==========================================
# 3. UI
# ==========================================
st.title("🤖 Thai Sentiment Analysis")
st.write("วิเคราะห์อารมณ์ข้อความภาษาไทย (Positive / Neutral / Negative)")

tab1, tab2 = st.tabs(["📝 พิมพ์ข้อความ", "📂 อัปโหลดไฟล์ JSON"])

# ==========================================
# Tab 1: Single Text
# ==========================================
with tab1:
    user_text = st.text_area("ใส่ข้อความภาษาไทย:", height=150)

    if st.button("ทำนายผล"):
        if user_text.strip():
            processed = clean_text(user_text)

            Xw = word_vec.transform([processed])
            Xc = char_vec.transform([processed])
            X = hstack([Xw, Xc])

            pred = model.predict(X)[0]

            st.subheader(f"ผลลัพธ์: {pred}")

            if pred == "positive":
                st.success("😊 Positive")
            elif pred == "negative":
                st.error("😡 Negative")
            else:
                st.info("😐 Neutral")
        else:
            st.warning("กรุณาใส่ข้อความก่อน")

# ==========================================
# Tab 2: JSON Batch
# ==========================================
with tab2:
    st.write("อัปโหลดไฟล์ JSON (ต้องมี key `text`)")

    uploaded_file = st.file_uploader("เลือกไฟล์", type=["json"])

    if uploaded_file is not None:
        try:
            input_data = json.load(uploaded_file)

            if "text" not in input_data:
                st.error("❌ JSON ต้องมี key ชื่อ `text`")
            else:
                texts = []
                ids = []

                for k, v in input_data["text"].items():
                    ids.append(k)
                    texts.append(clean_text(v))

                Xw = word_vec.transform(texts)
                Xc = char_vec.transform(texts)
                X = hstack([Xw, Xc])

                preds = model.predict(X)

                output = input_data.copy()
                output["sentiment"] = {}

                for i, doc_id in enumerate(ids):
                    output["sentiment"][doc_id] = preds[i]

                st.success("✅ ทำนายเสร็จแล้ว")

                json_result = json.dumps(output, ensure_ascii=False, indent=4)

                st.download_button(
                    "📥 ดาวน์โหลดผลลัพธ์",
                    data=json_result,
                    file_name="result_sentiment.json",
                    mime="application/json"
                )

                preview = pd.DataFrame({
                    "text": [input_data["text"][k] for k in ids[:5]],
                    "sentiment": [output["sentiment"][k] for k in ids[:5]]
                })

                st.write("ตัวอย่างผลลัพธ์")
                st.table(preview)

        except Exception as e:
            st.error(f"เกิดข้อผิดพลาด: {e}")