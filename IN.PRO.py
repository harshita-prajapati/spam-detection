import pandas as pd
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings; warnings.filterwarnings("ignore")


# --- 1. Load & Prepare Data ---
con = sqlite3.connect("spam.db")
df = pd.read_sql("SELECT v1, v2 FROM messages", con)
con.close()
df = df[["v1","v2"]].rename(columns={"v1":"Label","v2":"Text"})
df["Label"] = df["Label"].map({"ham":0, "spam":1})
print(f"Dataset: {len(df)} rows | Ham: {(df.Label==0).sum()} | Spam: {(df.Label==1).sum()}")
print(df.head())


# --- 2. 80/20 Split FIRST (stratified), then TF-IDF ---
# FIX 1: stratify=y  -> ham/spam ratio train ane test ma same rahe
# FIX 2: pehla split, pachhi TF-IDF fit sirf train par (data leakage nathi)
y = df["Label"]
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df["Text"], y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(max_features=3000, stop_words="english")
X_train = vectorizer.fit_transform(X_train_text)   # fit + transform on TRAIN only
X_test  = vectorizer.transform(X_test_text)        # only transform on TEST


# --- 3. Train Models ---
rf  = RandomForestClassifier(n_estimators=100, random_state=42)
svm = SVC(kernel="linear", probability=True, random_state=42)
nb  = MultinomialNB()
ensemble = VotingClassifier(
    estimators=[("rf",rf), ("svm",svm), ("nb",nb)], voting="soft"
)
models = {"Random Forest": rf, "SVM": svm, "Naive Bayes": nb, "Ensemble": ensemble}
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = {
        "pred": pred,
        "acc":  accuracy_score(y_test, pred),
        "prec": precision_score(y_test, pred),
        "rec":  recall_score(y_test, pred),
        "f1":   f1_score(y_test, pred),
    }
    print(f"\n{name}: Acc={results[name]['acc']:.4f}  Prec={results[name]['prec']:.4f}  "
          f"Rec={results[name]['rec']:.4f}  F1={results[name]['f1']:.4f}")
    

# --- 4. Plot: Confusion Matrices ---
fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))   # chhoto size (pehla 18 x 4 hatu)
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r["pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                annot_kws={"size": 9},
                xticklabels=["Ham","Spam"], yticklabels=["Ham","Spam"])
    ax.set_title(f"{name}\nAcc: {r['acc']:.2%}", fontsize=9, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("Actual", fontsize=8)
    ax.tick_params(labelsize=8)
plt.suptitle("Confusion Matrices", fontsize=11, fontweight="bold")
plt.tight_layout(); plt.savefig("confusion_matrices.png", dpi=150); plt.show()


# --- 5. Plot: Accuracy Comparison ---
colors = ["#2ecc71","#3498db","#e67e22","#e74c3c"]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(results.keys(), [r["acc"] for r in results.values()], color=colors, width=0.5)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.003,
            f"{b.get_height():.2%}", ha="center", fontweight="bold")
ax.set_ylim(0.90, 1.01); ax.set_ylabel("Accuracy"); ax.set_title("Model Accuracy Comparison", fontweight="bold")
plt.tight_layout(); plt.savefig("accuracy_comparison.png", dpi=150); plt.show()


# --- 6. Plot: All Metrics Grouped ---
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(4)  # 4 metrics
w = 0.18
for i, (name, r) in enumerate(results.items()):
    vals = [r["acc"], r["prec"], r["rec"], r["f1"]]
    ax.bar(x + i*w, vals, w, label=name, color=colors[i])
ax.set_xticks(x + 1.5*w); ax.set_xticklabels(["Accuracy","Precision","Recall","F1"])
ax.set_ylim(0.80, 1.05); ax.legend(); ax.set_title("All Metrics Comparison", fontweight="bold")
plt.tight_layout(); plt.savefig("metrics_comparison.png", dpi=150); plt.show()


# --- 7. Plot: Metric Heatmap ---
fig, ax = plt.subplots(figsize=(7, 3))
data = [[r["acc"],r["prec"],r["rec"],r["f1"]] for r in results.values()]
sns.heatmap(data, annot=True, fmt=".4f", cmap="YlGnBu", cbar=False, ax=ax,
            xticklabels=["Accuracy","Precision","Recall","F1"],
            yticklabels=list(results.keys()))
ax.set_title("Metric Heatmap", fontweight="bold")
plt.tight_layout(); plt.savefig("metric_heatmap.png", dpi=150); plt.show()
