# Spam Detection using Machine Learning

Email/SMS spam detection using **Random Forest, SVM, Naive Bayes** and a **Soft Voting Ensemble**.

## Features
- Text to numbers using TF-IDF (top 3000 words, stop words removed)
- Stratified 80/20 train-test split (no data leakage)
- 4 models compared: Random Forest, SVM, Naive Bayes, Ensemble
- Evaluation using Accuracy, Precision, Recall and F1-score
- Confusion matrix and comparison graphs

## Tech Stack
Python, pandas, scikit-learn, matplotlib, seaborn

## Files
- `IN.PRO.py` : main code (training, evaluation, plots)
- `spam.csv` : dataset (v1 = label, v2 = message text)

## How to Run
1. Install libraries: `pip install pandas matplotlib seaborn scikit-learn`
2. Keep `spam.csv` in the same folder as the code
3. Run: `python IN.PRO.py`
4.  ## Screenshots

![Prediction page](predict.png)
![Prediction result](predict-msg.png)
![Dataset](dashboard%20%282%29.png)
![Model comparison](model-comparison.png)
![Model comparison graph](model-comparison1.png)
![History](history.png)
