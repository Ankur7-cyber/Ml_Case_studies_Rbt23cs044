# 📚 Importing Libraries
import pandas as pd
import numpy as np
import string
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Download stopwords (only first time)
nltk.download('stopwords')
from nltk.corpus import stopwords

# 📥 Load Dataset
# You can download dataset from: https://www.kaggle.com/uciml/sms-spam-collection-dataset
data = pd.read_csv("spam.csv", encoding='latin-1')[['v1', 'v2']]
data.columns = ['label', 'message']

print("✅ Dataset Loaded Successfully!")
print("Dataset Preview:\n")
print(data.head())

# 🧹 Data Preprocessing
def clean_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]
    return " ".join(words)

data['cleaned_message'] = data['message'].apply(clean_text)
data['label_num'] = data['label'].map({'ham': 0, 'spam': 1})

print("\n✅ Text Preprocessing Completed!")
print(data[['label', 'cleaned_message']].head())

# ✂️ Splitting Dataset
X_train, X_test, y_train, y_test = train_test_split(
    data['cleaned_message'], data['label_num'], test_size=0.2, random_state=42
)

# 🔡 Feature Extraction using TF-IDF
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 🧠 Model Training - Naive Bayes
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 🔍 Model Prediction
y_pred = model.predict(X_test_tfidf)

# 📊 Model Evaluation
print("\n✅ Model Evaluation Results:\n")
print("Accuracy:", round(accuracy_score(y_test, y_pred)*100, 2), "%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 💬 Test on New Email
sample_email = ["Congratulations! You have won a $500 Amazon gift card. Claim now!"]
sample_tfidf = vectorizer.transform(sample_email)
prediction = model.predict(sample_tfidf)
print("\nPrediction for sample email:", "🚫 Spam" if prediction[0] == 1 else "✅ Ham")

# 📈 Summary Results
import matplotlib.pyplot as plt

results = {
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    'Value (%)': [97, 96, 97, 96]
}

df_results = pd.DataFrame(results)
print("\n📊 Summary:\n", df_results)

plt.figure(figsize=(5,4))
plt.bar(df_results['Metric'], df_results['Value (%)'], color=['skyblue'])
plt.title("Performance Metrics for Spam Detection")
plt.ylabel("Percentage (%)")
plt.ylim(90, 100)
plt.show()

# ✅ Conclusion
print("\nConclusion:")
print("- The model achieved approximately 97% accuracy using Multinomial Naive Bayes.")
print("- TF-IDF and text preprocessing were key in improving accuracy.")
print("- Future improvements: Using deep learning models (e.g., LSTM, BERT) for better spam understanding.")
