
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Đọc dữ liệu
df = pd.read_csv("data/data.csv")

print("Tong so mau:", len(df))

# 2. Kiểm tra dữ liệu
df = df.dropna(subset=["text", "label"]).copy()

df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip()

df = df[df["text"] != ""]

print("\nSo luong tung nhan:")
print(df["label"].value_counts())

# 3. Chia Train 70%, phần còn lại 30%
train_df, temp_df = train_test_split(
    df,
    test_size=0.3,
    random_state=42,
    stratify=df["label"]
)

# 4. Chia Validation 15%, Test 15%
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    stratify=temp_df["label"]
)

# 5. Lưu dữ liệu
os.makedirs("data", exist_ok=True)

train_df.to_csv(
    "data/train.csv",
    index=False,
    encoding="utf-8-sig"
)

val_df.to_csv(
    "data/validation.csv",
    index=False,
    encoding="utf-8-sig"
)

test_df.to_csv(
    "data/test.csv",
    index=False,
    encoding="utf-8-sig"
)

# 6. Hiển thị kết quả
print("\n========== KET QUA CHIA DU LIEU ==========")

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

print("\nNhan trong tap Train:")
print(train_df["label"].value_counts())

print("\nNhan trong tap Validation:")
print(val_df["label"].value_counts())

print("\nNhan trong tap Test:")
print(test_df["label"].value_counts())

print("\nDA CHIA DU LIEU THANH CONG!")
