
import os
import time
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from underthesea import word_tokenize
from sklearn.metrics import accuracy_score, f1_score, classification_report


# ==============================
# 1. CẤU HÌNH
# ==============================

MODEL_NAME = "vinai/phobert-base"
MAX_LENGTH = 128
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 2e-5

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Thiết bị đang sử dụng:", device)


# ==============================
# 2. ĐỌC DỮ LIỆU
# ==============================

train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/validation.csv")
test_df = pd.read_csv("data/test.csv")

labels = ["Negative", "Neutral", "Positive"]

label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for label, i in label2id.items()}

for df in [train_df, val_df, test_df]:
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip()

    unknown = set(df["label"]) - set(labels)
    if unknown:
        raise ValueError(f"Nhãn không hợp lệ: {unknown}")

print("\nSố mẫu Train:", len(train_df))
print("Số mẫu Validation:", len(val_df))
print("Số mẫu Test:", len(test_df))


# ==============================
# 3. TẢI TOKENIZER
# ==============================

print("\nĐang tải PhoBERT Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# ==============================
# 4. TIỀN XỬ LÝ VĂN BẢN
# ==============================

def preprocess_text(text):
    return word_tokenize(str(text), format="text")


# ==============================
# 5. TẠO DATASET
# ==============================

class SentimentDataset(Dataset):

    def __init__(self, dataframe):
        self.texts = dataframe["text"].tolist()
        self.labels = [
            label2id[label] for label in dataframe["label"]
        ]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        text = preprocess_text(self.texts[index])

        encoding = tokenizer(
            text,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }

        return item


train_dataset = SentimentDataset(train_df)
val_dataset = SentimentDataset(val_df)
test_dataset = SentimentDataset(test_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)


# ==============================
# 6. TẢI MÔ HÌNH PHOBERT
# ==============================

print("\nĐang tải mô hình PhoBERT...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label=id2label,
    label2id=label2id
)

model.to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==============================
# 7. HÀM ĐÁNH GIÁ
# ==============================

def evaluate(model, data_loader):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for batch in data_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                target.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    return accuracy, macro_f1


# ==============================
# 8. HUẤN LUYỆN PHOBERT
# ==============================

best_f1 = -1
os.makedirs("models/phobert", exist_ok=True)
os.makedirs("results", exist_ok=True)

start_time = time.time()

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

    for batch in train_loader:

        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        target = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=target
        )

        loss = outputs.loss
        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / max(len(train_loader), 1)

    val_accuracy, val_f1 = evaluate(
        model,
        val_loader
    )

    print("Training Loss:", round(avg_loss, 4))
    print("Validation Accuracy:", round(val_accuracy, 4))
    print("Validation Macro-F1:", round(val_f1, 4))

    if val_f1 > best_f1:

        best_f1 = val_f1

        model.save_pretrained("models/phobert")
        tokenizer.save_pretrained("models/phobert")

        print("Đã lưu mô hình tốt nhất!")


training_time = time.time() - start_time


# ==============================
# 9. ĐÁNH GIÁ TRÊN TẬP TEST
# ==============================

print("\n========== ĐÁNH GIÁ MÔ HÌNH ==========")

model = AutoModelForSequenceClassification.from_pretrained(
    "models/phobert"
)

model.to(device)

test_accuracy, test_f1 = evaluate(
    model,
    test_loader
)

print("Test Accuracy:", round(test_accuracy, 4))
print("Test Macro-F1:", round(test_f1, 4))
print("Training Time:", round(training_time, 2), "giây")


# ==============================
# 10. LƯU KẾT QUẢ
# ==============================

results = pd.DataFrame([{
    "Model": "PhoBERT",
    "Accuracy": test_accuracy,
    "Macro-F1": test_f1,
    "Training Time (seconds)": training_time
}])

results.to_csv(
    "results/phobert_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nĐã lưu kết quả tại results/phobert_results.csv")
print("Đã lưu mô hình tại models/phobert")
print("\nHOÀN THÀNH HUẤN LUYỆN PHOBERT!")
