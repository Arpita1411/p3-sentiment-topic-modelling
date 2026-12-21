import streamlit as st
import pandas as pd
from data_prep import map_sentiment

LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
st.title("Customer Review Sentiment Dashboard")
uploaded = st.file_uploader("Upload reviews CSV (needs Text, Score, ProductId columns)", type="csv")
if uploaded:
    df = pd.read_csv(uploaded).dropna(subset=["Text", "Score"])
    df["label"] = df["Score"].apply(map_sentiment).map(LABELS)   # original assumed a 'label' column that Reviews.csv doesn't have
    top = df["ProductId"].value_counts().head(50).index          # thousands of IDs would freeze the dropdown
    product = st.selectbox("Filter by product", top)
    filtered = df[df["ProductId"] == product]
    st.bar_chart(filtered["label"].value_counts())
    st.dataframe(filtered[["Text", "label"]].head(20))
