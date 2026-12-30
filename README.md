# Amazon Review Insight

Reading product reviews one by one takes too long. This app classifies them as positive or negative and flags uncertain ones for a person to check.

**Live demo:** https://amazon-review-insight-ewgw6lrakrcq2d8qczdkuq.streamlit.app
![Bulk CSV analysis](1.png)
![Bulk CSV analysis](2.png)

## Features
- Single review analysis with the words that influenced the result
- "Needs review" label when the positive probability is between 35% and 65%
- Bulk CSV analysis (needs a `review` column)
- Downloadable results

## Tech stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Streamlit, pytest, GitHub Actions

## Dataset
[Amazon Reviews for Sentiment Analysis](https://www.kaggle.com/datasets/bittlingmayer/amazonreviews): first 100,000 training reviews, duplicates removed. 1–2 stars are negative, 4–5 stars positive.

## Method
Text cleaning (negations kept) → TF-IDF → Logistic Regression, tuned with 3-fold cross-validation and evaluated on a 20% test set.

## Results

| Model | Accuracy | F1-score |
|---|---|---|
| Baseline (most frequent class) | [value] | – |
| TF-IDF + Logistic Regression | [value] | [value] |

![Confusion matrix](reports/confusion_matrix.png)

## Observed weaknesses
From a small hand-written test set:
- Neutral text is forced to a side: "I received it on Monday" was labelled Negative
- "Not as good as I expected" leaned positive (61%) and was flagged for review
- A clear positive, "My kids enjoy this toy every single day", was only 52% positive

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain: `python train.py`

## Limitations
English only, no neutral class, and sarcasm or mixed opinions can be misread.
