import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report


# ----------------
# CLEAN TEXT
# ----------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ----------------
# LOAD DATA
# ----------------

train = pd.read_csv("train.csv")
dev = pd.read_csv("dev.csv")
test = pd.read_csv("test.csv")

text_col = train.columns[0]
label_col = train.columns[-1]

# convert labels
train[label_col] = train[label_col].astype(int)
dev[label_col] = dev[label_col].astype(int)
test[label_col] = test[label_col].astype(int)


# clean text
train[text_col] = train[text_col].apply(clean_text)
dev[text_col] = dev[text_col].apply(clean_text)
test[text_col] = test[text_col].apply(clean_text)


# ----------------
# TF-IDF
# ----------------

vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3,5),
    max_features=15000
)

X_train = vectorizer.fit_transform(train[text_col])
X_dev = vectorizer.transform(dev[text_col])
X_test = vectorizer.transform(test[text_col])

y_train = train[label_col]
y_dev = dev[label_col]
y_test = test[label_col]


# ----------------
# MODEL
# ----------------

model = LinearSVC()

print("Training model...")
model.fit(X_train, y_train)


# ----------------
# VALIDATION
# ----------------

dev_pred = model.predict(X_dev)

print("\nDEV Accuracy:")
print(accuracy_score(y_dev, dev_pred))


# ----------------
# TEST EVALUATION
# ----------------

test_pred = model.predict(X_test)

print("\nTEST Accuracy:")
print(accuracy_score(y_test, test_pred))

print("\nClassification Report:")
print(classification_report(y_test, test_pred))


# ----------------
# LABEL MEANING
# ----------------

labels = {
    0: "Normal",
    1: "Toxic",
    2: "Hate Speech"
}


# ----------------
# DETECTION FUNCTION
# ----------------

def detect_hate_speech(text):

    text_clean = clean_text(text)

    text_vector = vectorizer.transform([text_clean])

    prediction = model.predict(text_vector)[0]

    print("\nInput:", text)
    print("Prediction:", labels[prediction])


# ----------------
# INTERACTIVE MODE
# ----------------

print("\nModel ready. Type sentences to detect hate speech.")

while True:

    sentence = input("\nEnter sentence (type 'exit' to stop): ")

    if sentence.lower() == "exit":
        print("Program stopped.")
        break

    detect_hate_speech(sentence)