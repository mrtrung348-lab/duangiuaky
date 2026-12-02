import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Dự báo giá nhà Việt Nam", layout="wide")

# Mô hình được lưu cùng thư mục với ứng dụng.
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "vietnam_housing_best_model.joblib"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

pipeline = load_model()

# Khởi tạo hoặc lấy Explainer tối ưu bằng cách cache
@st.cache_resource
def get_shap_explainer(_model, feature_names):
    return shap.Explainer(_model, feature_names=feature_names)

# Giao diện chính
st.title("🏠 Hệ thống dự đoán & giải thích giá nhà Việt Nam")
st.write("Ứng dụng sử dụng mô hình học máy tốt nhất để ước lượng giá trị bất động sản dựa trên các thuộc tính vật lý.")

if pipeline is None:
    st.error(f"Không tìm thấy mô hình tại `{MODEL_PATH}`. Vui lòng kiểm tra lại đường dẫn lưu trữ!")
else:
    # Tạo Form để tránh việc thay đổi input tự động reload giao diện liên tục
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Thông số căn nhà")
        with st.form("input_form"):
            area = st.number_input("Diện tích (m2)", min_value=1.0, max_value=1000.0, value=75.0, step=1.0)
            frontage = st.number_input("Mặt tiền (m)", min_value=0.0, max_value=100.0, value=5.0, step=0.5)
            access_road = st.number_input("Đường vào rộng (m)", min_value=0.0, max_value=100.0, value=4.0, step=0.5)
            floors = st.number_input("Số tầng", min_value=1.0, max_value=50.0, value=3.0, step=1.0)
            bedrooms = st.number_input("Số phòng ngủ", min_value=1.0, max_value=50.0, value=3.0, step=1.0)
            bathrooms = st.number_input("Số phòng tắm", min_value=1.0, max_value=50.0, value=2.0, step=1.0)

            legal_status = st.selectbox("Tình trạng pháp lý", ["Have certificate", "No information", "Others"])
            furniture_state = st.selectbox("Trạng thái nội thất", ["Basic", "Full", "No information", "Others"])
            house_direction = st.selectbox("Hướng nhà", ["Northeast", "East", "Southeast", "South", "Southwest", "West", "Northwest", "North", "No information"])
            balcony_direction = st.selectbox("Hướng ban công", ["Northeast", "East", "Southeast", "South", "Southwest", "West", "Northwest", "North", "No information"])

            address = st.text_input("Địa chỉ chi tiết", "Đường Nguyễn Văn Cừ, Quận Long Biên, Hà Nội")
            
            # Nút Submit của Form giúp gom các thay đổi lại để xử lý một lần
            predict_btn = st.form_submit_button("Tính toán giá dự báo", type="primary")

    with col2:
        if predict_btn:
            # Tạo cấu trúc dữ liệu đầu vào
            input_data = {
                'Area': area,
                'Frontage': frontage,
                'Access Road': access_road,
                'Floors': floors,
                'Bedrooms': bedrooms,
                'Bathrooms': bathrooms,
                'Legal status': legal_status,
                'Furniture state': furniture_state,
                'House direction': house_direction,
                'Balcony direction': balcony_direction,
                'Address': address
            }
            df_input = pd.DataFrame([input_data])

            with st.spinner("Mô hình đang phân tích..."):
                # Dự đoán giá
                predicted_price = pipeline.predict(df_input)[0]

                # Hiển thị kết quả dự đoán nổi bật
                st.success(f"### 💰 Giá nhà dự báo ước tính: **{predicted_price:.4f} tỷ VNĐ**")

                # Trực quan hóa đóng góp đặc trưng (SHAP)
                st.subheader("📊 Giải thích đóng góp từ SHAP")

                preprocessor = pipeline.named_steps['preprocessor']
                model = pipeline.named_steps['model']

                # Biến đổi dữ liệu đầu vào
                X_trans = preprocessor.transform(df_input)

                if hasattr(preprocessor, 'get_feature_names_out'):
                    feature_names = preprocessor.get_feature_names_out()
                else:
                    feature_names = [f"col_{i}" for i in range(X_trans.shape[1])]

                # Sử dụng hàm giải thích được cache
                explainer = get_shap_explainer(model, tuple(feature_names))
                shap_values = explainer(X_trans)

                # Tạo đồ thị matplotlib
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.plots.waterfall(shap_values[0], max_display=10, show=False)
                plt.tight_layout()

                st.pyplot(fig)
        else:
            st.info("Điền thông tin và ấn nút 'Tính toán giá dự báo' để xem kết quả và biểu đồ phân tích SHAP.")
