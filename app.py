import streamlit as st
import joblib
from preprocess import clean_text


model = joblib.load('models/sentiment_model.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')

st.title(" Product Review Sentiment Analyzer")
review = st.text_area("Enter your product review:")

if st.button("Analyze"):
    clean_review = clean_text(review)
    vectorized = vectorizer.transform([clean_review])
    prediction = model.predict(vectorized)[0]

    if prediction == 1:
        st.error("Negative Review ")
    elif prediction == 2:
        st.success("Positive Review ")
    else:
        st.info("Neutral Review ")
        
