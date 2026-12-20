from transformers import AutoTokenizer

model_name = "vinai/phobert-base"

print("Đang kiểm tra quyền truy cập...")

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("TẢI TOKENIZER THÀNH CÔNG!")
