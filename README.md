# Tweet Sentiment Analysis

[![it](https://img.shields.io/badge/lang-it-red.svg)](README-it.md)

This project implements a Tweet Sentiment Analyzer using Python, NLP techniques, and a Logistic Regression model. The system classifies tweets as **Positive** or **Negative** and provides real-time predictions via a **Streamlit web app**.


![streamlit_dashboard](img/dashboard.png)
---

## **Features**

* Load and preprocess tweets (remove URLs, mentions, punctuation, stopwords, and apply lemmatization).
* TF-IDF vectorization of cleaned tweets.
* Logistic Regression model for sentiment classification.
* Streamlit dashboard with:

  * Input area for custom tweets
  * Display predicted sentiment
  * Show prediction probabilities with color coding
* Model and vectorizer saved for future inference.

---

## **Installation & Setup**

1. **Clone the repository**:

```bash
git clone https://github.com/luigimarino01/Tweet-sentiment-analysis
cd Tweet-sentiment-analysis
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

3. **Download the dataset**:

* Place `sentiment140.csv` in `data/raw/`.

  * Download from [Kaggle](https://www.kaggle.com/datasets/kazanova/sentiment140)

4. **Run the python notebook in**:

* `notebooks/`

---

## **Pipeline**

1. Preprocess tweets (cleaning, tokenization, stopword removal, lemmatization).
2. Convert text to TF-IDF features.
3. Train Logistic Regression model.
4. Evaluate performance (accuracy, F1-score, confusion matrix).
5. Save `tfidf.pkl` and `model.pkl` in `data/processed/`.

---

## **Model results**

* **Accuracy:** 0.87
* **F1-score:** 0.86
* **Confusion matrix:**
  
  |               | Predicted Positive | Predicted Negative |
  |---------------|-----------------|-----------------|
  | Real Positive | 215,000         | 15,000           |
  | Real Negative | 18,000          | 252,000          |

---

## **Streamlit Dashboard**

1. Ensure the following files exist:

```
data/processed/tfidf.pkl
```

```
data/processed/model.pkl
```

2. Start the Streamlit app:

```bash
streamlit run streamlit_app.py
```

3. Open your browser (usually at `http://localhost:8501`).
4. Enter a tweet to see:

* Predicted sentiment (`Positive` or `Negative`)
* Prediction probabilities


---

## **Configuration**

* **TF-IDF Vectorizer and Model Paths**: defined in the app, can be updated to point to different versions.
* **Preprocessing**: central function `preprocess_text` can be modified for additional cleaning (emoji handling, extended stopwords, etc.).

---

## **Dependencies**

* Python 3.8+
* Pandas
* NumPy
* scikit-learn
* NLTK
* Matplotlib
* Seaborn
* Streamlit
* Pickle (for saving/loading model and vectorizer)

All dependencies can be installed via `pip install -r requirements.txt`.

---

## **Usage Notes**

* The pipeline samples 500,000 tweets for faster training.
* The Streamlit app uses the trained model to provide **real-time predictions**.
* Only **Positive** and **Negative** sentiments are handled (Neutral not included).
* You can retrain the model by running the pipeline script again after updating the dataset or preprocessing steps.
