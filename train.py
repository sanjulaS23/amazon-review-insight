import bz2, json
from itertools import islice
import joblib, kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from src.preprocess import clean_text

def load(n=100_000):
    path = kagglehub.dataset_download("bittlingmayer/amazonreviews")
    with bz2.open(f"{path}/train.ft.txt.bz2", "rt", encoding="utf-8") as f:
        rows = [line.split(" ", 1) for line in islice(f, n)]
    df = pd.DataFrame(rows, columns=["label", "review"])
    df["y"] = (df["label"] == "__label__2").astype(int)
    df["review"] = df["review"].str.strip()
    return df.drop_duplicates(subset="review")

df = load()
X_train, X_test, y_train, y_test = train_test_split(
    df["review"], df["y"], test_size=0.2, random_state=42, stratify=df["y"])

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(preprocessor=clean_text, min_df=3,
                              sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=1000)),
])
grid = GridSearchCV(pipe, {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__max_features": [30_000, 60_000],
    "clf__C": [0.5, 1, 4],
}, scoring="f1", cv=3, n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)
model = grid.best_estimator_

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
sure = (proba <= 0.35) | (proba >= 0.65)

metrics = {
    "baseline_accuracy": accuracy_score(y_test, baseline.predict(X_test)),
    "accuracy": accuracy_score(y_test, pred),
    "f1": f1_score(y_test, pred),
    "confident_share": float(np.mean(sure)),
    "confident_accuracy": accuracy_score(y_test[sure], pred[sure]),
    "best_params": grid.best_params_,
}
print(metrics)
with open("reports/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["Negative", "Positive"])
plt.savefig("reports/confusion_matrix.png", dpi=200)

errors = pd.DataFrame({"review": X_test, "actual": y_test,
                       "p_positive": proba})[pred != y_test]
errors["wrongness"] = (errors["p_positive"] - errors["actual"]).abs()
errors.sort_values("wrongness", ascending=False).head(50).to_csv(
    "reports/errors.csv", index=False)

joblib.dump(model, "models/sentiment.joblib", compress=3)