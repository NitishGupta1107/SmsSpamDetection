# retrain_from_csv.py
import pandas as pd
import nltk, string, pickle
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# ensure NLTK data is available (you probably already did this)
nltk.download("punkt")
nltk.download("stopwords")

ps = PorterStemmer()

def transform_text_simple(text):
    try:
        text = text.lower()
        words = nltk.word_tokenize(text)
    except Exception:
        words = str(text).lower().split()
    # keep only alnum tokens, remove stopwords and punctuation, then stem
    tokens = [w for w in words if w.isalnum() and w not in stopwords.words("english")]
    tokens = [ps.stem(w) for w in tokens]
    return " ".join(tokens)

# Load CSV — try utf-8, fall back to latin-1
csv_path = "spam.csv"
try:
    df = pd.read_csv(csv_path, encoding="utf-8")
except Exception:
    df = pd.read_csv(csv_path, encoding="latin-1")

# the original dataset may have extra columns; detect message and label columns
# common columns: ['v1','v2'] or ['label','text'] or ['target','text']
if "text" in df.columns and "target" in df.columns:
    label_col, text_col = "target", "text"
elif "v1" in df.columns and "v2" in df.columns:
    label_col, text_col = "v1", "v2"
elif "label" in df.columns and "message" in df.columns:
    label_col, text_col = "label", "message"
else:
    # try heuristics
    possible_text = [c for c in df.columns if df[c].dtype == object and df[c].str.len().mean() > 10]
    possible_label = [c for c in df.columns if df[c].nunique() <= 10 and df[c].dtype != float]
    text_col = possible_text[0] if possible_text else df.columns[-1]
    label_col = possible_label[0] if possible_label else df.columns[0]

print(f"Using text column: {text_col}, label column: {label_col}")

# clean labels: convert spam/ham to 1/0 if needed
labels = df[label_col].astype(str).str.lower().map(lambda x: 1 if "spam" in x else 0)

# transform text
texts = df[text_col].astype(str).map(transform_text_simple)

# split & train (so we don't accidentally overfit when notebook used different approach)
X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.15, random_state=42, stratify=labels)

# build pipeline and fit
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", MultinomialNB())
])
pipeline.fit(X_train, y_train)

# Save vectorizer and model separately (app.py expects vectorizer.pkl and model.pkl)
tfidf = pipeline.named_steps["tfidf"]
model = pipeline.named_steps["clf"]

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Saved vectorizer.pkl and model.pkl")
# optional: quick accuracy print
acc = pipeline.score(X_test, y_test)
print(f"Test accuracy: {acc:.4f}")

