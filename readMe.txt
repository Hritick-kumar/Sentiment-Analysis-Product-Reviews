Project Title: Sentiment Analysis of Product Reviews

Description:
This project classifies product reviews as Positive, Negative, or Neutral using Logistic Regression on TF-IDF vectors.
The primary goal is to build an automated system that can help businesses or customers understand the overall tone of product feedback without manually reading each review.


Key feature:

1.Text Preprocessing: Includes lowercasing, stopword removal, punctuation handling, and token normalization using a custom clean_text function.

2.Vectorization: Utilizes TF-IDF (Term Frequency-Inverse Document Frequency) to convert raw text into numerical feature vectors that reflect the importance of words in a document.

3.Model Training: Employs Logistic Regression, a robust and interpretable algorithm, to learn patterns from labeled training data and predict sentiments of unseen reviews.

4.Model Evaluation: Includes performance testing on a separate labeled dataset (test.txt) with visual outputs like bar charts and confusion matrix to assess accuracy and sentiment distribution.

5.Interactive UI: Implements a Streamlit-based interface for real-time input and analysis, allowing users to CHECK THE REVIEW IS Negative, Positive OR Neutral.
(Here we can only check the positive and negative review as dataset only containing positive and negative data so neutral may not in use because
model is only trained on the basus of positive and negative review)



Steps:

## i do not uploaded train.txt file as it was very large in size so kindly use the train.txt file of own to train the model .


1. Data Loading from train.txt and test.txt. ( i loaded the data upto 50000 lines using iteration because whole data loading takes longer time
than ususal so to check the model is getting trained properly or not i used the data upyo 50000 line only)
besides i commented the code which can be used for training the model using all the data of data set 


2. Text Preprocessing (stopword removal, tokenization, lemmatization)
3. TF-IDF Vectorization
4. Model Training using Logistic Regression

5. Evaluation using Accuracy, Precision, Recall, F1-score
(more data set use to train give mores good accuracy ,Precision, recall and f1-score)



6. Streamlit Interface for live review classification

Tools:
- Python, NLTK, Scikit-learn, Streamlit, Joblib

Files:
- preprocess.py
- train_model.py
- app.py
- models/sentiment_model.pkl
- models/vectorizer.pkl
- data/train.txt, data/test.txt


1.  Project Overview
This project performs Sentiment Analysis of Product Reviews using machine learning. 
The goal is to classify customer reviews into positive, negative, or neutral sentiment based on their textual content using TF-IDF and Logistic Regression.

2. 📁 Folder Structure

SentimentAnalysis/
│
├── data/
│   ├── train.txt          # Labeled training data 
│   └── test.txt           # Labeled or unlabeled test data
│
├── models/
│   ├── sentiment_model.pkl  # Trained model
│   └── vectorizer.pkl       # TF-IDF vectorizer
│
├── preprocess.py         # Text cleaning, stopword removal, lemmatization
├── train_model.py        # Model training and evaluation
├── app.py                # Streamlit interface for live testing
├── requirements.txt      # List of required libraries
└── readMe.txt            # Project documentation (this file)

3. Required Libraries


nltk
pandas
scikit-learn
joblib
streamlit

4.  How to Run the Code
a. Example requirements.txt content:

nltk
pandas
scikit-learn
joblib
streamlit


b.Run Commands (from root folder):
# Step 1: Train the model
python train_model.py

# Step 2: Launch the web app
streamlit run app.py

c. Files to Edit/Configure:
Ensure data/train.txt and data/test.txt exist in the correct format .

Output models will be saved to models/ folder.

Input & Output Explanation
a. Input:
Text file containing lines like:

__label__1 This product is terrible...
__label__2 Absolutely love this item!

b. Output:
Trained model: models/sentiment_model.pkl

TF-IDF vectorizer: models/vectorizer.pkl

Evaluation Metrics: Accuracy, Precision, Recall, F1-score (printed in terminal)

In Streamlit: Classification result (Positive, Negative, or Neutral)


## How to Test with New Data

a. Steps to Test:
After training, run the Streamlit app:

streamlit run app.py
In the browser interface, enter a new product review and click "Analyze".

The model will classify the sentiment as:

Positive 

Negative 

Neutral 


