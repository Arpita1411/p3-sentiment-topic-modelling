import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          Trainer, TrainingArguments)
from data_prep import load_reviews

df = load_reviews()
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
ds = Dataset.from_pandas(df[["clean_text", "label"]].reset_index(drop=True))
ds = ds.map(lambda b: tok(b["clean_text"], truncation=True, padding="max_length", max_length=128), batched=True)
ds = ds.train_test_split(test_size=0.2, seed=42)

model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=3)

def metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {"accuracy": accuracy_score(p.label_ids, preds),
            "macro_f1": f1_score(p.label_ids, preds, average="macro")}

args = TrainingArguments(output_dir="./bert_sentiment", num_train_epochs=3,
                         per_device_train_batch_size=16,
                         eval_strategy="epoch",       # was 'evaluation_strategy' (renamed in transformers >= 4.46)
                         save_strategy="epoch", load_best_model_at_end=True)
Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["test"],
        compute_metrics=metrics).train()
