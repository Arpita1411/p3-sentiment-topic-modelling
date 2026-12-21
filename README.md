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
**Status:** The full pipeline runs end to end and is tested on a synthetic dataset (made by `generate_synthetic_data.py`), so the numbers from that run are not reported here. Results on the real Amazon Fine Food Reviews dataset will be added here; `run_on_colab.ipynb` reproduces them on a GPU.

## Notes
- Train/test split happens **before** resampling/scaling to avoid data leakage.
