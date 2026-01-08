import os
import pandas as pd
from sklearn.model_selection import train_test_split

import torch
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset

# ----------------------
# CONFIG
# ----------------------
DATA_PATH = "data/conversations.csv"
MODEL_DIR = "models/manipulation_detector"
RANDOM_STATE = 42

LABEL2ID = {
    "normal": 0,
    "gaslighting": 1,
    "coercion": 2,
    "emotional_blackmail": 3,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must have 'text' and 'label' columns")

    df["label_id"] = df["label"].map(LABEL2ID)

    if df["label_id"].isna().any():
        unknown = df[df["label_id"].isna()]["label"].unique()
        raise ValueError(f"Unknown labels found in CSV: {unknown}")

    return df


def tokenize_function(examples, tokenizer):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )


def main():
    print("Loading data...")
    df = load_data()

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["label_id"],
    )

    print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")

    train_dataset = Dataset.from_pandas(
        train_df[["text", "label_id"]].rename(columns={"label_id": "labels"})
    )
    test_dataset = Dataset.from_pandas(
        test_df[["text", "label_id"]].rename(columns={"label_id": "labels"})
    )

    print("Loading tokenizer and model...")
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer), batched=True
    )
    test_dataset = test_dataset.map(
        lambda x: tokenize_function(x, tokenizer), batched=True
    )

    train_dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "labels"]
    )
    test_dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "labels"]
    )

    # ✅ SAFE TrainingArguments (compatible with old transformers)
    training_args = TrainingArguments(
        output_dir="models/tmp",
        learning_rate=5e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_dir="models/logs",
    )

    # ✅ RE-CREATED Trainer (this was missing)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )

    print("Training model...")
    trainer.train()

    os.makedirs(MODEL_DIR, exist_ok=True)
    print("Saving model...")
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    print("✅ Training completed successfully!")


if __name__ == "__main__":
    main()
