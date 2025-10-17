import streamlit as st
import joblib

# Tải mô hình đã huấn luyện
model = joblib.load('svm_tfidf_model.pkl')

# Khởi tạo tiêu đề
st.title("Sentiment Analysis")
st.sidebar.header("Điều hướng")
st.sidebar.radio("Chọn chức năng", ("Dashboard", "Test Demo", "Upload CSV"))

# Giao diện cho việc nhập comment
st.subheader("Nhập comment của bạn:")
comment = st.text_area("Gõ comment tại đây:")

# Dự đoán khi người dùng nhấn nút
if st.button("Dự đoán cảm xúc"):
    if comment:
        prediction = model.predict([comment])[0]
        labels = {0: "negative", 1: "positive", 2: "neutral"}
        result = labels[prediction]
        st.write(f"Cảm xúc dự đoán: **{result}**")
    else:
        st.write("Vui lòng nhập comment để phân tích.")