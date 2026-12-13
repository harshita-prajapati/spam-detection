import os
import sqlite3
from datetime import datetime

from flask import Flask, redirect, render_template, request, url_for

from model import load_or_train

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "history.db")

app = Flask(__name__)
bundle = load_or_train()
MODEL_NAMES = list(bundle["models"].keys())


def db():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


with db() as con:
    con.execute(
        """CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message TEXT NOT NULL,
            model TEXT NOT NULL,
            label TEXT NOT NULL,
            score REAL NOT NULL,
            created TEXT NOT NULL)"""
    )


@app.route("/", methods=["GET", "POST"])
def predict():
    result, text, chosen = None, "", "Ensemble"
    error = None
    if request.method == "POST":
        text = request.form.get("message", "").strip()
        chosen = request.form.get("model", "Ensemble")
        if chosen not in MODEL_NAMES:
            chosen = "Ensemble"
        if not text:
            error = "Type a message first, then press Check message."
        else:
            X = bundle["vectorizer"].transform([text])
            votes = {}
            for name, m in bundle["models"].items():
                votes[name] = {
                    "label": "Spam" if m.predict(X)[0] == 1 else "Ham",
                    "score": float(m.predict_proba(X)[0][1]),
                }
            result = {"model": chosen, **votes[chosen], "votes": votes}
            with db() as con:
                con.execute(
                    "INSERT INTO history (message, model, label, score, created) VALUES (?,?,?,?,?)",
                    (text, chosen, result["label"], result["score"],
                     datetime.now().strftime("%d %b %Y, %H:%M")),
                )
    return render_template("predict.html", result=result, text=text,
                           chosen=chosen, models=MODEL_NAMES, error=error, page="predict")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", s=bundle["stats"], page="dashboard")


@app.route("/models")
def compare():
    return render_template("compare.html", metrics=bundle["metrics"], page="compare")


@app.route("/history")
def history():
    with db() as con:
        rows = con.execute("SELECT * FROM history ORDER BY id DESC LIMIT 200").fetchall()
    return render_template("history.html", rows=rows, page="history")


@app.route("/history/clear", methods=["POST"])
def clear_history():
    with db() as con:
        con.execute("DELETE FROM history")
    return redirect(url_for("history"))


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=False, use_reloader=False)
