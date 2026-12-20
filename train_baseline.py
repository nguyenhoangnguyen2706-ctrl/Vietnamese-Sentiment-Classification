
import os
import time
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

# =====================================
# 1. ĐỌC DỮ LIỆU
# =====================================

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

X_train = train_df["text"].astype(str)
y_train = train_df["label"]

X_test = test_df["text"].astype(str)
y_test = test_df["label"]

print("Đã đọc dữ liệu thành công!")
print("Số mẫu train:", len(X_train))
print("Số mẫu test:", len(X_test))

print("\nNhãn huấn luyện:")
print(y_train.value_counts())

# =====================================
# 2. TẠO THƯ MỤC
# =====================================

os.makedirs("models/logistic_regression", exist_ok=True)
os.makedirs("models/svm", exist_ok=True)
os.makedirs("results", exist_ok=True)

results = []

# =====================================
# 3. HÀM HUẤN LUYỆN VÀ ĐÁNH GIÁ
# =====================================

def train_model(model, model_name, save_path):

    print("\n================================")
    print("ĐANG HUẤN LUYỆN:", model_name)
    print("================================")

    start_time = time.time()

    # Chuyển văn bản thành TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2)
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Huấn luyện mô hình
    model.fit(X_train_tfidf, y_train)

    training_time = time.time() - start_time

    # Dự đoán
    y_pred = model.predict(X_test_tfidf)

    # Tính Accuracy và Macro-F1
    labels = sorted(y_train.unique())

    accuracy = accuracy_score(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    print("Accuracy:", round(accuracy, 4))
    print("Macro-F1:", round(macro_f1, 4))
    print("Thời gian:", round(training_time, 2), "giây")

    print("\nBáo cáo phân loại:")
    print(classification_report(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0
    ))

    # Lưu mô hình và bộ TF-IDF
    joblib.dump(
        {
            "model": model,
            "vectorizer": vectorizer
        },
        save_path
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro-F1": macro_f1,
        "Training Time (seconds)": training_time
    })


# =====================================
# 4. LOGISTIC REGRESSION
# =====================================

logistic_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

train_model(
    logistic_model,
    "TF-IDF + Logistic Regression",
    "models/logistic_regression/model.pkl"
)


# =====================================
# 5. SUPPORT VECTOR MACHINE
# =====================================

svm_model = LinearSVC(
    class_weight="balanced"
)

train_model(
    svm_model,
    "TF-IDF + SVM",
    "models/svm/model.pkl"
)


# =====================================
# 6. LƯU KẾT QUẢ
# =====================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/baseline_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n================================")
print("KẾT QUẢ SO SÁNH BASELINE")
print("================================")

print(results_df.to_string(index=False))

print("\nĐã lưu kết quả tại results/baseline_results.csv")
print("Đã lưu hai mô hình thành công!")
