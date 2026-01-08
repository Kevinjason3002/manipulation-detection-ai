import os
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

MODEL_DIR = "models/manipulation_detector"

ID2LABEL = {
    0: "normal",
    1: "gaslighting",
    2: "coercion",
    3: "emotional_blackmail",
}


def load_model():
    if not os.path.exists(MODEL_DIR):
        raise FileNotFoundError(
            f"Model directory not found at {MODEL_DIR}. Train the model first using train.py"
        )

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


def predict_text(text: str):
    tokenizer, model = load_model()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128,
    )

    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).squeeze().tolist()

    pred_id = int(torch.argmax(logits, dim=-1).item())
    label = ID2LABEL[pred_id]
    confidence = probs[pred_id]

    return {
        "text": text,
        "predicted_label": label,
        "confidence": float(confidence),
        "all_probs": {
            ID2LABEL[i]: float(p) for i, p in enumerate(probs)
        },
    }


if __name__ == "__main__":
    while True:
        user_text = input("\nEnter a message (or 'q' to quit): ")
        if user_text.lower() == "q":
            break

        result = predict_text(user_text)
        print("\nPrediction:")
        print(f"Label      : {result['predicted_label']}")
        print(f"Confidence : {result['confidence']:.4f}")
        print("All probs  :", result["all_probs"])
