import pandas as pd
from preprocess import clean_text


#loading data from a file
# This function reads a file and returns a DataFrame with cleaned text and labels
def load_data(file_path):
    data = []
    labels = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for i, line in enumerate(file):
            if i > 50000: break
 #   with open(file_path, 'r', encoding='utf-8') as file:
  #      for line in file:
            parts = line.strip().split(' ', 1)
            if len(parts) == 2:
                label = int(parts[0].replace('__label__', ''))
                text = clean_text(parts[1])
                data.append(text)
                labels.append(label)
    return pd.DataFrame({'text': data, 'label': labels})


# main training function

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import joblib

print(" Loading data...")
df = load_data('data/train.txt')


print(" Data loaded. Splitting and preprocessing...")
X_train, X_val, y_train, y_val = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)



print(" Data vectorized. Starting training...")
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

print(" Training complete. Evaluating model...")

y_pred = model.predict(X_val_tfidf)
print(classification_report(y_val, y_pred))

# Saving  model and vectorizer
joblib.dump(model, 'models/sentiment_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("Accuracy:", accuracy_score(y_val, y_pred))
print("Precision:", precision_score(y_val, y_pred, average='weighted'))
print("Recall:", recall_score(y_val, y_pred, average='weighted'))
print("F1 Score:", f1_score(y_val, y_pred, average='weighted'))
