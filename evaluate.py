
import os
import pandas as pd

# Tạo thư mục kết quả nếu chưa có
os.makedirs("results", exist_ok=True)

# Đọc kết quả baseline
baseline_path = "results/baseline_results.csv"
phobert_path = "results/phobert_results.csv"

if not os.path.exists(baseline_path):
    raise FileNotFoundError(
        "Không tìm thấy baseline_results.csv. "
        "Hãy chạy train_baseline.py trước."
    )

if not os.path.exists(phobert_path):
    raise FileNotFoundError(
        "Không tìm thấy phobert_results.csv. "
        "Hãy chạy train_phobert.py trước."
    )

baseline_df = pd.read_csv(baseline_path)
phobert_df = pd.read_csv(phobert_path)

# Gộp kết quả
comparison_df = pd.concat(
    [baseline_df, phobert_df],
    ignore_index=True
)

# Làm tròn số liệu
comparison_df["Accuracy"] = comparison_df["Accuracy"].round(4)
comparison_df["Macro-F1"] = comparison_df["Macro-F1"].round(4)
comparison_df["Training Time (seconds)"] = (
    comparison_df["Training Time (seconds)"].round(2)
)

# Sắp xếp theo Macro-F1 giảm dần
comparison_df = comparison_df.sort_values(
    by="Macro-F1",
    ascending=False
)

# Lưu kết quả
comparison_df.to_csv(
    "results/comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

# Hiển thị kết quả
print("\n========== BẢNG SO SÁNH CÁC MÔ HÌNH ==========")
print(comparison_df.to_string(index=False))

print("\nĐã lưu bảng so sánh tại: results/comparison.csv")

print("\n========== MÔ HÌNH CÓ MACRO-F1 CAO NHẤT ==========")
best_model = comparison_df.iloc[0]

print("Mô hình:", best_model["Model"])
print("Accuracy:", best_model["Accuracy"])
print("Macro-F1:", best_model["Macro-F1"])
print("Thời gian huấn luyện:",
      best_model["Training Time (seconds)"], "giây")
