
import os
import pandas as pd
from datasets import load_dataset

# 1. Tải bộ dữ liệu
print("Dang tai bo du lieu tu Hugging Face...")

dataset = load_dataset(
    "h-i-e-u/vietnamese-SA-dataset",
    split="train"
)

df = dataset.to_pandas()

print("Tong so du lieu:", len(df))
print("Cac cot:", df.columns.tolist())

# 2. Kiểm tra cấu trúc dữ liệu
if not {"text", "label"}.issubset(df.columns):
    raise ValueError("Dataset khong co cot text va label!")

df = df[["text", "label"]].copy()

# 3. Chuẩn hóa nhãn
label_mapping = {
    "POS": "Positive",
    "NEG": "Negative",
    "NEU": "Neutral"
}

df["label"] = (
    df["label"]
    .astype(str)
    .str.strip()
    .str.upper()
    .map(label_mapping)
)

# 4. Làm sạch dữ liệu
df = df.dropna(subset=["text", "label"]).copy()

df["text"] = df["text"].astype(str).str.strip()

df = df[df["text"] != ""]

# 5. Loại bỏ câu trùng lặp
df["text_key"] = (
    df["text"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

df = df.drop_duplicates(
    subset=["text_key"],
    keep="first"
)

# 6. Lấy 100 câu cho mỗi nhãn
selected_data = []

for label in ["Positive", "Negative", "Neutral"]:

    label_df = df[df["label"] == label]

    print(f"So mau {label}: {len(label_df)}")

    if len(label_df) < 100:
        raise ValueError(
            f"Nhan {label} khong du 100 mau!"
        )

    sample = label_df.sample(
        n=100,
        random_state=42
    )

    selected_data.append(sample)

# 7. Gộp dữ liệu
final_df = pd.concat(
    selected_data,
    ignore_index=True
)

final_df = final_df[["text", "label"]]

# Xáo trộn thứ tự
final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# 8. Lưu dữ liệu
os.makedirs("data", exist_ok=True)

final_df.to_csv(
    "data/data.csv",
    index=False,
    encoding="utf-8-sig"
)

# 9. Kiểm tra kết quả
print("\n========== KET QUA ==========")

print("Tong so mau:", len(final_df))

print("\nSo luong tung nhan:")
print(final_df["label"].value_counts())

print("\nDa tao thanh cong 300 mau!")
print("File luu tai: data/data.csv")
