import re
import pandas as pd

def map_sentiment(score: int) -> int:
    """1-2 stars -> 0 (negative), 3 -> 1 (neutral), 4-5 -> 2 (positive)."""
    if score >= 4: return 2
    if score == 3: return 1
    return 0

def clean(text: str) -> str:
    text = re.sub(r"<.*?>", "", text)
    return re.sub(r"[^a-zA-Z0-9\s.,!?]", "", text).strip()

def load_reviews(path="Reviews.csv", n=45000, seed=42) -> pd.DataFrame:
    df = pd.read_csv(path).dropna(subset=["Text", "Score"])
    df = df.sample(min(n, len(df)), random_state=seed)   # original crashed if file had < n rows
    df["label"] = df["Score"].apply(map_sentiment)
    df["clean_text"] = df["Text"].apply(clean)
    return df
