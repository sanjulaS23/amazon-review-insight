import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Review Insight", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("models/sentiment.joblib")

model = load_model()
tfidf = model.named_steps["tfidf"]
clf = model.named_steps["clf"]

def label(p):
    if p >= 0.65:
        return "Positive"
    if p <= 0.35:
        return "Negative"
    return "Needs review"

st.title("Amazon Review Insight")
single, bulk = st.tabs(["One review", "Bulk CSV"])

with single:
    text = st.text_area("Paste an English product review")
    if st.button("Analyze") and text.strip():
        x = tfidf.transform([text])
        if x.nnz == 0:
            st.warning("No known words found. Try a longer English review.")
        else:
            p = clf.predict_proba(x)[0, 1]
            st.metric(label(p), f"{p:.0%} positive probability")
            contrib = x.multiply(clf.coef_[0]).toarray()[0]
            table = pd.DataFrame({"term": tfidf.get_feature_names_out(),
                                  "effect": contrib})
            table = table[table["effect"] != 0]
            table = table.sort_values("effect", key=abs, ascending=False)
            st.subheader("Why (negative values push toward Negative)")
            st.bar_chart(table.head(10).set_index("term"))

with bulk:
    file = st.file_uploader("CSV with a 'review' column", type="csv")
    if file:
        data = pd.read_csv(file)
        if "review" not in data.columns:
            st.error("The CSV needs a column named 'review'.")
        else:
            data = data.dropna(subset=["review"]).copy()
            if data.empty:
                st.error("No reviews found in the file.")
            else:
                data["p_positive"] = model.predict_proba(
                    data["review"].astype(str))[:, 1]
                data["sentiment"] = data["p_positive"].apply(label)
                st.bar_chart(data["sentiment"].value_counts())
                st.subheader("Most negative reviews")
                st.dataframe(data.sort_values("p_positive").head(20))
                st.download_button("Download results",
                                   data.to_csv(index=False),
                                   "results.csv", "text/csv")