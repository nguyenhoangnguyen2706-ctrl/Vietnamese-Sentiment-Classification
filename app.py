
import streamlit as st
import joblib
import torch
import pandas as pd

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from underthesea import word_tokenize


# =====================================
# 1. CẤU HÌNH GIAO DIỆN
# =====================================

st.set_page_config(
    page_title="Phân loại cảm xúc văn bản",
    page_icon="💬",
    layout="centered"
)

st.title("💬 PHÂN LOẠI CẢM XÚC VĂN BẢN")
st.write(
    "Ứng dụng sử dụng Machine Learning và Deep Learning "
    "để phân loại cảm xúc văn bản tiếng Việt."
)

st.divider()


# =====================================
# 2. CẤU HÌNH MÔ HÌNH
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LABELS = ["Negative", "Neutral", "Positive"]


# =====================================
# 3. TẢI MÔ HÌNH BASELINE
# =====================================

@st.cache_resource
def load_baseline(path):
    return joblib.load(path)


# =====================================
# 4. TẢI MÔ HÌNH PHOBERT
# =====================================

@st.cache_resource
def load_phobert():

    tokenizer = AutoTokenizer.from_pretrained(
        "models/phobert"
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        "models/phobert"
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# =====================================
# 5. TIỀN XỬ LÝ VĂN BẢN
# =====================================

def preprocess_text(text):
    return word_tokenize(text, format="text")


# =====================================
# 6. DỰ ĐOÁN BASELINE
# =====================================

def predict_baseline(text, model_path):

    saved_data = load_baseline(model_path)

    model = saved_data["model"]
    vectorizer = saved_data["vectorizer"]

    # Baseline được huấn luyện trên văn bản gốc
    text_tfidf = vectorizer.transform([text])

    prediction = model.predict(text_tfidf)[0]

    return prediction

# =====================================
# 7. DỰ ĐOÁN PHOBERT
# =====================================

def predict_phobert(text):

    tokenizer, model = load_phobert()

    processed_text = preprocess_text(text)

    encoding = tokenizer(
        processed_text,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        prediction_id = torch.argmax(
            probabilities,
            dim=1
        ).item()

    label = model.config.id2label[prediction_id]

    return label


# =====================================
# 8. HIỂN THỊ KẾT QUẢ
# =====================================

def display_result(model_name, prediction):

    if prediction == "Positive":

        st.success(
            f"😊 {model_name}: Tích cực (Positive)"
        )

    elif prediction == "Negative":

        st.error(
            f"😞 {model_name}: Tiêu cực (Negative)"
        )

    else:

        st.info(
            f"😐 {model_name}: Trung tính (Neutral)"
        )


# =====================================
# 9. GIAO DIỆN NHẬP VĂN BẢN
# =====================================

st.subheader("1. Nhập văn bản cần phân loại")

user_text = st.text_area(
    "Nội dung văn bản:",
    placeholder="Ví dụ: Sản phẩm rất tốt, tôi rất hài lòng!",
    height=130
)

st.subheader("2. Chọn mô hình")

model_options = [
    "TF-IDF + Logistic Regression",
    "TF-IDF + SVM",
    "PhoBERT",
    "So sánh cả 3 mô hình"
]

selected_model = st.selectbox(
    "Mô hình phân loại:",
    model_options
)


# =====================================
# 10. NÚT DỰ ĐOÁN
# =====================================

if st.button("🔍 PHÂN LOẠI CẢM XÚC", use_container_width=True):

    if not user_text.strip():

        st.warning("Vui lòng nhập văn bản trước khi dự đoán.")

    else:

        try:

            st.divider()
            st.subheader("3. Kết quả phân loại")

            with st.spinner("Đang phân tích văn bản..."):

                if selected_model == "TF-IDF + Logistic Regression":

                    prediction = predict_baseline(
                        user_text,
                        "models/logistic_regression/model.pkl"
                    )

                    display_result(
                        selected_model,
                        prediction
                    )

                elif selected_model == "TF-IDF + SVM":

                    prediction = predict_baseline(
                        user_text,
                        "models/svm/model.pkl"
                    )

                    display_result(
                        selected_model,
                        prediction
                    )

                elif selected_model == "PhoBERT":

                    prediction = predict_phobert(user_text)

                    display_result(
                        selected_model,
                        prediction
                    )

                else:

                    predictions = []

                    lr_prediction = predict_baseline(
                        user_text,
                        "models/logistic_regression/model.pkl"
                    )

                    svm_prediction = predict_baseline(
                        user_text,
                        "models/svm/model.pkl"
                    )

                    phobert_prediction = predict_phobert(
                        user_text
                    )

                    predictions.append({
                        "Mô hình": "Logistic Regression",
                        "Cảm xúc": lr_prediction
                    })

                    predictions.append({
                        "Mô hình": "SVM",
                        "Cảm xúc": svm_prediction
                    })

                    predictions.append({
                        "Mô hình": "PhoBERT",
                        "Cảm xúc": phobert_prediction
                    })

                    result_df = pd.DataFrame(predictions)

                    st.table(result_df)

                    st.write("Kết quả dự đoán của từng mô hình:")

                    for item in predictions:

                        display_result(
                            item["Mô hình"],
                            item["Cảm xúc"]
                        )

            st.success("Đã phân loại văn bản thành công!")

        except Exception as e:

            st.error(f"Có lỗi xảy ra: {e}")


# =====================================
# 11. THÔNG TIN ỨNG DỤNG
# =====================================

st.divider()

st.caption(
    "Đề tài: Phân loại cảm xúc hoặc chủ đề văn bản"
)

st.caption(
    "Các nhãn phân loại: Positive - Negative - Neutral"
)

st.caption(
    f"Thiết bị thực thi: {DEVICE}"
)
