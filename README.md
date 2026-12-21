# Review Sentiment Analysis & Topic Modelling

Fine-tunes BERT for 3-class sentiment on Amazon Fine Food Reviews, discovers topics with BERTopic, and includes a Streamlit dashboard.

## Data
Download Reviews.csv from https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews. A synthetic sample generator is included for testing.

## Run
```bash
pip install -r requirements.txt
python train_bert.py   # GPU recommended
python topics.py
streamlit run app.py
```

## Results
_Add your real metrics here after running on the real dataset. (The `generate_synthetic_data.py` script only exists so the code can be tested; its numbers are not results.)_

## Notes
- Train/test split happens **before** resampling/scaling to avoid data leakage.
