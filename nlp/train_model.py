import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, f1_score

# =========================
# 1. LOAD DATA
# =========================

train_df = pd.read_csv("train.csv")
dev_df = pd.read_csv("dev.csv")
test_df = pd.read_csv("test.csv")

# Rename columns to match expected names
train_df = train_df.rename(columns={"free_text": "text", "label_id": "label"})
dev_df = dev_df.rename(columns={"free_text": "text", "label_id": "label"})
test_df = test_df.rename(columns={"free_text": "text", "label_id": "label"})

print("Train size:", len(train_df))
print("Dev size:", len(dev_df))
print("Test size:", len(test_df))

# =========================
# 2. CLEAN TEXT
# =========================

def clean_text(text):

    text = str(text).lower()

    replacements = {
        "vl":"vãi",
        "vcl":"vãi",
        "dm":"đm",
        "clm":"đm"
    }

    for k,v in replacements.items():
        text = text.replace(k,v)

    return text

train_df["text"] = train_df["text"].apply(clean_text)
dev_df["text"] = dev_df["text"].apply(clean_text)
test_df["text"] = test_df["text"].apply(clean_text)

# =========================
# 3. CONVERT TO DATASET
# =========================

train_ds = Dataset.from_pandas(train_df)
dev_ds = Dataset.from_pandas(dev_df)
test_ds = Dataset.from_pandas(test_df)

# =========================
# 4. TOKENIZER
# =========================

tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")

def tokenize(batch):

    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

train_ds = train_ds.map(tokenize, batched=True)
dev_ds = dev_ds.map(tokenize, batched=True)
test_ds = test_ds.map(tokenize, batched=True)

train_ds.set_format("torch", columns=["input_ids","attention_mask","label"])
dev_ds.set_format("torch", columns=["input_ids","attention_mask","label"])
test_ds.set_format("torch", columns=["input_ids","attention_mask","label"])

# =========================
# 5. MODEL
# =========================

model = AutoModelForSequenceClassification.from_pretrained(
    "vinai/phobert-base",
    num_labels=3
)

# =========================
# 6. METRICS
# =========================

def compute_metrics(pred):

    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted")

    return {
        "accuracy": acc,
        "f1": f1
    }

# =========================
# 7. TRAINING SETTINGS
# =========================

training_args = TrainingArguments(

    output_dir="./results",

    learning_rate=2e-5,

    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,

    num_train_epochs=5,

    weight_decay=0.01,

    eval_strategy="epoch",

    save_strategy="epoch",

    load_best_model_at_end=True
)

# =========================
# 8. TRAINER
# =========================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_ds,

    eval_dataset=dev_ds,

    tokenizer=tokenizer,

    compute_metrics=compute_metrics,

    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

# =========================
# 9. TRAIN
# =========================

trainer.train()

# =========================
# 10. TEST EVALUATION
# =========================

results = trainer.evaluate(test_ds)

print("Test Results:", results)

# =========================
# 11. SAVE MODEL
# =========================

trainer.save_model("toxic_model")
tokenizer.save_pretrained("toxic_model")