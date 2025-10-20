# streamlit_app.py

import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

with open('data/processed/tfidf.pkl', 'rb') as f:
    tfidf = pickle.load(f)

with open('data/processed/model.pkl', 'rb') as f:
    model = pickle.load(f)


st.title("📊 Tweet Sentiment Analyzer")
st.markdown("Enter a tweet below and see the predicted sentiment in real-time.")

tweet = st.text_area("Enter your tweet here:")

if st.button("Predict"):
    if tweet.strip() == "":
        st.warning("Please enter a tweet to predict.")
    else:
       
        clean_tweet = preprocess_text(tweet)
        X_input = tfidf.transform([clean_tweet])
        
        pred = model.predict(X_input)[0]
        pred_prob = model.predict_proba(X_input)[0]

        color_map = {'Negative': 'red', 'Positive': 'green'}
        
        st.text(f"Predicted sentiment: {pred}")
        
        st.subheader("Prediction probabilities:")
        st.markdown(f"""
        <span style='display:inline-block;width:15px;height:15px;background-color:green;margin-right:5px'></span>
        Positive: {pred_prob[list(model.classes_).index("Positive")]*100:.1f}%
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <span style='display:inline-block;width:15px;height:15px;background-color:red;margin-right:5px'></span>
        Negative: {pred_prob[list(model.classes_).index("Negative")]*100:.1f}%
        """, unsafe_allow_html=True)
