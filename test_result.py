import json
from sklearn.metrics import accuracy_score, classification_report

ground_truth = "train_sentiment.json"
prediction = "result_sentiment.json"
# ---------------------------
# Load JSON files
# ---------------------------
with open(ground_truth, encoding="utf-8") as f:
    gt = json.load(f)

with open(prediction, encoding="utf-8") as f:
    pred = json.load(f)

# ---------------------------
# Extract labels
# ---------------------------
y_true = []
y_pred = []

for key in gt["sentiment"]:
    if key in pred["sentiment"]:
        y_true.append(gt["sentiment"][key])
        y_pred.append(pred["sentiment"][key])

# ---------------------------
# Evaluate
# ---------------------------
acc = accuracy_score(y_true, y_pred)

print("✅ Accuracy:", round(acc, 4))
print("\n=== Classification Report ===")
print(classification_report(y_true, y_pred))

errors = []

for key in gt["sentiment"]:
    if key in pred["sentiment"]:
        if gt["sentiment"][key] != pred["sentiment"][key]:
            errors.append({
                "id": key,
                "true": gt["sentiment"][key],
                "pred": pred["sentiment"][key],
                "text": gt["text"].get(key, "")
            })

print(f"❌ จำนวนที่ทำนายผิด: {len(errors)}")

# ดู 5 ตัวอย่างแรก
for e in errors[:5]:
    print("\n---")
    print("ID:", e["id"])
    print("Text:", e["text"])
    print("True:", e["true"])
    print("Pred:", e["pred"])

    import pandas as pd

df = pd.DataFrame({
    "id": list(gt["sentiment"].keys()),
    "true": [gt["sentiment"][k] for k in gt["sentiment"]],
    "pred": [pred["sentiment"].get(k) for k in gt["sentiment"]]
})

df["correct"] = df["true"] == df["pred"]
df.to_csv("compare_result.csv", index=False, encoding="utf-8-sig")

print("📁 Saved compare_result.csv")