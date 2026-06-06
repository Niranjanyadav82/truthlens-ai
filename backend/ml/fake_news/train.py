
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

texts = [
    "Breaking news government announces reform",
    "Aliens landed in India yesterday"
]

labels = [0, 1]

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression())
])

model.fit(texts, labels)

joblib.dump(model, "fake_news_model.pkl")

print("Model trained successfully")
