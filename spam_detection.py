from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# More training messages
messages = [
    "Win free money",
    "Free recharge offer",
    "Congratulations you won prize",
    "Limited time offer claim now",
    "You are selected for free gift",
    "Earn money fast",

    "Call me tomorrow",
    "Let us meet today",
    "Are you coming home",
    "Please send the notes",
    "See you at college",
    "How are you doing"
]

# Labels: 1 = Spam, 0 = Not Spam
labels = [
    1, 1, 1, 1, 1, 1,   # Spam
    0, 0, 0, 0, 0, 0    # Not Spam
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)

model = MultinomialNB()
model.fit(X, labels)

# Test message
msg = ["call"]
msg_vector = vectorizer.transform(msg)

result = model.predict(msg_vector)

if result[0] == 1:
    print("SPAM MESSAGE")
else:
    print("NOT SPAM MESSAGE")
