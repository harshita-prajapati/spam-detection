[Live Demo](https://spam-detection-y1ie.onrender.com/)

# Spam Detection using Machine Learning

Email/SMS spam detection using **Random Forest, SVM, Naive Bayes** and a **Soft Voting Ensemble**, with a **Flask web app**.

## Features
- Text to numbers using TF-IDF (top 3000 words, stop words removed)
- Stratified 80/20 train-test split (no data leakage)
- 4 models compared: Random Forest, SVM, Naive Bayes, Ensemble
- Evaluation using Accuracy, Precision, Recall and F1-score
- Confusion matrix and comparison graphs
- Flask web app with 4 pages: Check a message, Dataset, Model comparison, History

## Tech Stack
Python, pandas, scikit-learn, matplotlib, seaborn, Flask

## Files
- `IN.PRO.py` : main code (training, evaluation, plots)
- `spam.db` : SQLite database (v1 = label, v2 = message text)
- `app.py`, `model.py`, `templates/`, `static/` : Flask web app

## How to Run the Script
1. Install libraries: `pip install pandas matplotlib seaborn scikit-learn`
2. Keep `spam.db` in the same folder as the code
3. Run: `python IN.PRO.py`

## How to Run the Web App
1. Install libraries: `pip install flask pandas scikit-learn`
2. Run: `python app.py`
3. Open `http://127.0.0.1:5000` in your browser

## Screenshots

![Prediction page](predict.png)
![Prediction result](predict-msg.png)
![Dataset](dashboard%20%282%29.png)
![Model comparison](model-comparison.png)
![Model comparison graph](model-comparison1.png)
![History](history.png)
