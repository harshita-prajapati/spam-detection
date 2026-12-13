"""Models: same data split, TF-IDF and classifiers as IN_PRO.py (nothing changed)."""
import os
import warnings
warnings.filterwarnings("ignore")
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "spam.csv")
CACHE = os.path.join(BASE, "model_cache.joblib")


def train():
    df = pd.read_csv(CSV, encoding="latin-1")
    df = df[["v1", "v2"]].rename(columns={"v1": "Label", "v2": "Text"})
    df["Label"] = df["Label"].map({"ham": 0, "spam": 1})

    y = df["Label"]
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["Text"], y, test_size=0.2, random_state=42, stratify=y
    )
    vectorizer = TfidfVectorizer(max_features=3000, stop_words="english")
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    svm = SVC(kernel="linear", probability=True, random_state=42)
    nb = MultinomialNB()
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("svm", svm), ("nb", nb)], voting="soft"
    )
    models = {"Random Forest": rf, "SVM": svm, "Naive Bayes": nb, "Ensemble": ensemble}

    metrics = {}
    for name, model in models.items():
        print(f"Training {name} ...", flush=True)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics[name] = {
            "acc": accuracy_score(y_test, pred),
            "prec": precision_score(y_test, pred),
            "rec": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
        }

    return {
        "vectorizer": vectorizer,
        "models": models,
        "metrics": metrics,
        "stats": {
            "total": len(df),
            "ham": int((df.Label == 0).sum()),
            "spam": int((df.Label == 1).sum()),
            "train": len(y_train),
            "test": len(y_test),
        },
        "csv_mtime": os.path.getmtime(CSV),
    }


def load_or_train():
    """Training is quick, but the result is still cached after the first run."""
    if os.path.exists(CACHE):
        try:
            bundle = joblib.load(CACHE)
            if bundle.get("csv_mtime") == os.path.getmtime(CSV):
                return bundle
        except Exception:
            pass
    print("Training models (first run only, a few seconds) ...", flush=True)
    bundle = train()
    joblib.dump(bundle, CACHE)
    return bundle
