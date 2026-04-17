import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


# Load dataset
data = pd.read_csv("spam_ham_dataset.csv", encoding='latin-1')


# Use correct columns from your dataset
data = data[['label_num', 'text']]
data.columns = ['label', 'message']
print(data.head())

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    data['message'], data['label'], test_size=0.2, random_state=42
)

# Convert text into numerical data
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train the model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Make predictions
predictions = model.predict(X_test_vec)

# Print accuracy
print("Accuracy:", accuracy_score(y_test, predictions))

# Test with your own message
msg = ["Congratulations! You have won a free prize. Click now!"]
msg_vec = vectorizer.transform(msg)

prediction = model.predict(msg_vec)

if prediction[0] == 1:
    print("Prediction: Spam")
else:
    print("Prediction: Not Spam")