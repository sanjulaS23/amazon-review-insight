# Amazon Review Insight

Sellers get too many reviews to read one by one. This app classifies Amazon product reviews as positive or negative, explains each prediction and flags uncertain ones for a person to check.

**Live demo:** https://amazon-review-insight-ewgw6lrakrcq2d8qczdkuq.streamlit.app/

## Features
- Single review analysis with the words that influenced the result
- "Needs review" label for uncertain predictions
- Bulk analysis of a CSV file with a `review` column
- Downloadable results

## Tech stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Streamlit, pytest, GitHub Actions

## Dataset
[Amazon Reviews for Sentiment Analysis](https://www.kaggle.com/datasets/bittlingmayer/amazonreviews) (first 100,000 training reviews, duplicates removed).
1–2 stars are negative and 4–5 stars are positive.

## Method
1. Clean the text, keeping negations such as "not"
2. Convert it to TF-IDF features
3. Train Logistic Regression, tuned with 3-fold cross-validation
4. Evaluate once on a 20% test set

## Results

| Model | Accuracy | F1-score |
|---|---|---|
| Baseline (most frequent class) | [value] | – |
| TF-IDF + Logistic Regression | [value] | [value] |

![Confusion matrix](reports/confusion_matrix.png)

## Error analysis
[Two or three patterns you found in `reports/errors.csv`]

## Run locally

```bash
git clone https://github.com/[username]/amazon-review-insight.git
cd amazon-review-insight
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest
python train.py               # only needed to retrain
streamlit run app.py
```

## Project structure

```text
src/preprocess.py   text cleaning
train.py            training and evaluation
app.py              Streamlit app
tests/              unit tests
models/             saved model
reports/            metrics, confusion matrix, errors
notebooks/          exploration
```

## Limitations
- English reviews only
- No neutral class
- Can miss sarcasm and mixed opinions
