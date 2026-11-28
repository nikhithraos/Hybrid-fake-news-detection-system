"""
train.py - trains a fake news detector and saves the model.

Put Fake.csv and True.csv (Kaggle "Fake and Real News Dataset")
in the same folder as this file, then run:  python train.py
"""
import re
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 1. Load data (label: 1 = fake, 0 = real)
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")
fake["label"] = 1
real["label"] = 0
df = pd.concat([fake, real], ignore_index=True)

# 2. Combine title + text
df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")

# 3. Clean text
def clean(t):
    t = t.lower()
    t = re.sub(r"^.*?\(reuters\)\s*-\s*", "", t)  # remove source tag that leaks the answer
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

df["content"] = df["content"].apply(clean)
df = df[df["content"].str.len() > 0]

# 4. Split
X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 5. TF-IDF
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, max_features=50000)
Xtr = vectorizer.fit_transform(X_train)
Xte = vectorizer.transform(X_test)

# 6. Train and compare two models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
}
results = []
best_name, best_model, best_f1 = None, None, -1
for name, model in models.items():
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    results.append({"Model": name, "Accuracy": round(acc, 4), "Precision": round(prec, 4),
                    "Recall": round(rec, 4), "F1": round(f1, 4)})
    print(f"\n{name}\n  Accuracy {acc:.4f} | Precision {prec:.4f} | Recall {rec:.4f} | F1 {f1:.4f}")
    print("  Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(y_test, pred))
    if f1 > best_f1:
        best_name, best_model, best_f1 = name, model, f1

# 7. Save best model, vectorizer and results table
with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
pd.DataFrame(results).to_csv("results.csv", index=False)
print(f"\nSaved best model: {best_name}")
