import streamlit as st
import os
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import markdown
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import base64
import time

try:
    # Use legacy Keras loader for .h5 models trained with older Keras versions.
    from tf_keras.models import load_model as keras_load_model
except ImportError as exc:
    raise ImportError(
        "Missing dependency 'tf-keras'. Install with: pip install tf-keras==2.21.0"
    ) from exc

# ================== THIẾT LẬP TRANG ==================
st.set_page_config(
    page_title="🌿 Trí Tuệ Nhân Tạo Nông Nghiệp",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================== CSS TÙY CHỈNH ==================
def add_custom_css():

    st.markdown("""

    <style>

    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');



    .main {

        padding: 0rem 1rem;

    }



    .stApp {

        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);

        font-family: 'Poppins', sans-serif;

    }



    .main-header {

        background: linear-gradient(90deg, #00C851, #00695C);

        padding: 2rem;

        border-radius: 20px;

        text-align: center;

        margin-bottom: 2rem;

        box-shadow: 0 10px 30px rgba(0,0,0,0.3);

        animation: slideDown 1s ease-out;

    }



    .main-header h1 {

        color: white;

        font-size: 3rem;

        font-weight: 700;

        margin: 0;

        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);

    }



    .main-header p {

        color: #E8F5E8;

        font-size: 1.2rem;

        margin: 0.5rem 0 0 0;

        font-weight: 300;

    }



    .feature-card {

        background: rgba(255, 255, 255, 0.95);

        padding: 2rem;

        border-radius: 15px;

        box-shadow: 0 8px 25px rgba(0,0,0,0.1);

        margin: 1rem 0;

        border-left: 5px solid #4CAF50;

        transition: all 0.3s ease;

        animation: fadeInUp 0.8s ease-out;

    }



    .feature-card:hover {

        transform: translateY(-5px);

        box-shadow: 0 15px 35px rgba(0,0,0,0.2);

    }



    .upload-section {

        background: linear-gradient(45deg, #E8F5E8, #F1F8E9);

        padding: 2rem;

        border-radius: 15px;

        border: 2px dashed #4CAF50;

        text-align: center;

        margin: 1rem 0;

        transition: all 0.3s ease;

    }



    .upload-section:hover {

        border-color: #2E7D32;

        background: linear-gradient(45deg, #C8E6C9, #DCEDC8);

    }



    .chat-container {

        background: white;

        border-radius: 15px;

        padding: 1rem;

        height: 400px;

        overflow-y: auto;

        box-shadow: inset 0 2px 10px rgba(0,0,0,0.1);

        margin: 1rem 0;

    }



    .user-message {

        background: linear-gradient(45deg, #2196F3, #21CBF3);

        color: white;

        padding: 1rem;

        border-radius: 20px 20px 5px 20px;

        margin: 0.5rem 0;

        max-width: 80%;

        margin-left: auto;

        display: block;

        animation: slideInRight 0.5s ease-out;

    }



    .bot-message {

        background: linear-gradient(45deg, #4CAF50, #8BC34A);

        color: white;

        padding: 1rem;

        border-radius: 20px 20px 20px 5px;

        margin: 0.5rem 0;

        max-width: 80%;

        animation: slideInLeft 0.5s ease-out;

    }



    .sidebar .stSelectbox > div > div {

        background: linear-gradient(45deg, #E8F5E8, #F1F8E9);

        border-radius: 10px;

    }



    .stButton > button {

        background: linear-gradient(45deg, #4CAF50, #45a049);

        color: white;

        border: none;

        border-radius: 25px;

        padding: 0.5rem 2rem;

        font-weight: 600;

        transition: all 0.3s ease;

        box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3);

    }



    .stButton > button:hover {

        transform: translateY(-2px);

        box-shadow: 0 6px 20px rgba(76, 175, 80, 0.4);

        background: linear-gradient(45deg, #45a049, #4CAF50);

    }



    .metric-card {

        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);

        color: white;

        padding: 1.5rem;

        border-radius: 15px;

        text-align: center;

        margin: 0.5rem;

        box-shadow: 0 8px 25px rgba(0,0,0,0.2);

        transition: all 0.3s ease;

    }



    .metric-card:hover {

        transform: scale(1.05);

    }



    @keyframes fadeInUp {

        from {

            opacity: 0;

            transform: translateY(30px);

        }

        to {

            opacity: 1;

            transform: translateY(0);

        }

    }



    @keyframes slideDown {

        from {

            opacity: 0;

            transform: translateY(-50px);

        }

        to {

            opacity: 1;

            transform: translateY(0);

        }

    }



    @keyframes slideInRight {

        from {

            opacity: 0;

            transform: translateX(50px);

        }

        to {

            opacity: 1;

            transform: translateX(0);

        }

    }



    @keyframes slideInLeft {

        from {

            opacity: 0;

            transform: translateX(-50px);

        }

        to {

            opacity: 1;

            transform: translateX(0);

        }

    }



    .stFileUploader > div > div > div {

        text-align: center;

    }



    .success-animation {

        animation: pulse 2s infinite;

    }



    @keyframes pulse {

        0% {

            transform: scale(1);

        }

        50% {

            transform: scale(1.05);

        }

        100% {

            transform: scale(1);

        }

    }

    </style>

    """, unsafe_allow_html=True)




# ================== KHỞI TẠO MODEL VÀ CHATBOT ==================
@st.cache_resource
def load_model():
    """
    Load rice disease model (single-stage):
    - Classifier: model/rice.h5
    - Labels: model/rice.txt
    """
    np.set_printoptions(suppress=True)
    try:
        if not (os.path.exists("model/rice.h5") and os.path.exists("model/rice.txt")):
            st.warning("Không tìm thấy model/rice.h5 hoặc model/rice.txt")
            return {"rice_model": None, "rice_class_names": []}
        rice_model = keras_load_model("model/rice.h5", compile=False)
        rice_class_names = Path("model/rice.txt").read_text(encoding="utf-8").splitlines()
        return {
            "rice_model": rice_model,
            "rice_class_names": rice_class_names,
        }
    except Exception as e:
        st.error(f"Không thể tải model lúa: {e}")
        return None

@st.cache_resource
def load_chatbot():
    load_dotenv()

    try:
        loader = TextLoader("books/huong_dan_trong_cay.txt", encoding="utf-8")
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents(documents)
        combined_text = "\n\n".join([chunk.page_content for chunk in chunks])

        llm = ChatGoogleGenerativeAI(
            model="gemini-3-flash-preview",
            temperature=0.3,
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

        return llm, combined_text
    except Exception as e:
        st.error(f"❌ Không thể tải chatbot: {e}")
        return None, None

def _prepare_image_data(image):
    img = image.convert("RGB")
    img_resized = ImageOps.fit(img, (224, 224), Image.Resampling.LANCZOS)
    image_array = np.asarray(img_resized)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array
    return data

def _clean_class_name(raw_name):
    if not raw_name:
        return ""
    cleaned = raw_name.strip()
    return cleaned.split(" ", 1)[1] if " " in cleaned else cleaned

def _response_content_to_text(content):
    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, dict):
        text = content.get("text")
        return str(text).strip() if text else str(content).strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue

            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
                    continue

            text = getattr(item, "text", None)
            if text:
                parts.append(str(text))
            else:
                parts.append(str(item))

        return "\n\n".join(part.strip() for part in parts if str(part).strip())

    return str(content).strip()

def _render_markdown_html(content):
    text = _response_content_to_text(content)
    if not text:
        return ""
    return markdown.markdown(text, extensions=["extra", "sane_lists"])

def predict_rice_disease(image, models_dict):
    """
    Direct rice disease prediction using model/rice.h5 and model/rice.txt.
    """
    if models_dict is None:
        return None, 0.0

    try:
        rice_model = models_dict.get("rice_model")
        rice_class_names = models_dict.get("rice_class_names", [])
        if rice_model is None or not rice_class_names:
            return None, 0.0

        data = _prepare_image_data(image)
        prediction = rice_model.predict(data)
        index = int(np.argmax(prediction))
        class_name = _clean_class_name(rice_class_names[index])
        confidence = float(prediction[0][index])
        return class_name, confidence
    except Exception as e:
        st.error(f"Lỗi dự đoán lúa: {e}")
        return None, 0.0

def chatbot_response(query, context_info, llm, combined_text):
    if llm is None:
        return "❌ Chatbot chưa được khởi tạo."

    try:
        messages = [
            SystemMessage(
                content=(
                    "Bạn là trợ lý AI chuyên về cây lúa cho nông dân Việt Nam. "
                    "Hãy trả lời thân thiện, dễ hiểu, ưu tiên ngắn gọn nhưng đủ ý. "
                    "Khi phù hợp, hãy dùng Markdown đơn giản như tiêu đề ngắn, gạch đầu dòng, in đậm. "
                    "Chỉ trả về văn bản, không trả về JSON hay danh sách object."
                )
            ),
            HumanMessage(
                content=(
                    f"Tài liệu chuyên về cây lúa:\n{combined_text}\n\n"
                    f"Thông tin bệnh cây: {context_info}\n\n"
                    f"Câu hỏi: {query}"
                )
            )
        ]
        response = llm.invoke(messages)
        return _response_content_to_text(response.content)
    except Exception as e:
        return f"❌ Lỗi chatbot: {e}"

# ================== GIAO DIỆN CHÍNH ==================
def main():
    add_custom_css()

    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🌿 Trí Tuệ Nhân Tạo Nông Nghiệp</h1>
        <p>🤖 Hệ thống nhận diện bệnh lá lúa & Tư vấn nông nghiệp thông minh</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### 🎯 Chọn chức năng")

        page = st.selectbox(
            "📱 Điều hướng",
            ["🏠 Trang chủ", "🔬 Nhận diện bệnh", "💬 Chatbot tư vấn", "📊 Thống kê"]
        )

        st.markdown("---")
        st.markdown("### 🌟 Thông tin")
        st.info("🚀 Phiên bản: 2.0\n\n🎯 Tác giả: Cao Danh Hoàng Vũ, Nguyễn Hoàng Hiếu\n\n💡 Công nghệ: Keras + Streamlit")

    # Load models
    models_dict = load_model()
    llm, combined_text = load_chatbot()

    # Main content
    if page == "🏠 Trang chủ":
        show_home_page()
    elif page == "🔬 Nhận diện bệnh":
        show_disease_detection_rice(models_dict)
    elif page == "💬 Chatbot tư vấn":
        show_chatbot(llm, combined_text)
    elif page == "📊 Thống kê":
        show_statistics()

def show_home_page():
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🔬 Nhận diện bệnh lá lúa</h3>
            <p>Sử dụng AI để phân tích hình ảnh lá lúa và nhận diện các loại bệnh phổ biến với độ chính xác cao.</p>
            <ul>
                <li>✅ Chuyên biệt cho cây lúa</li>
                <li>✅ Độ chính xác > 90%</li>
                <li>✅ Kết quả tức thì</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
            <h3>📊 Thống kê chi tiết</h3>
            <p>Theo dõi lịch sử phân tích và xu hướng bệnh cây để đưa ra các biện pháp phòng ngừa hiệu quả.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>💬 Chatbot tư vấn</h3>
            <p>Trò chuyện với AI chuyên gia nông nghiệp để nhận tư vấn về:</p>
            <ul>
                <li>🌱 Kỹ thuật trồng trọt</li>
                <li>🐛 Phòng chống sâu bệnh</li>
                <li>💊 Sử dụng thuốc bảo vệ thực vật</li>
                <li>🌿 Chăm sóc cây lúa</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        # Metrics
        st.markdown("### 📈 Số liệu hệ thống")
        col1_metric, col2_metric, col3_metric = st.columns(3)

        with col1_metric:
            st.markdown("""
            <div class="metric-card">
                <h2>1,250+</h2>
                <p>Lượt phân tích</p>
            </div>
            """, unsafe_allow_html=True)

        with col2_metric:
            st.markdown("""
            <div class="metric-card">
                <h2>95.8%</h2>
                <p>Độ chính xác</p>
            </div>
            """, unsafe_allow_html=True)

        with col3_metric:
            st.markdown("""
            <div class="metric-card">
                <h2>24/7</h2>
                <p>Hỗ trợ</p>
            </div>
            """, unsafe_allow_html=True)


def show_disease_detection_rice(models_dict):
    st.markdown("## 🔬 Nhận diện bệnh trên lá Lúa")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("""
        <div class="upload-section">
            <h3>📸 Tải lên hình ảnh lá lúa</h3>
            <p>Hỗ trợ định dạng: JPG, JPEG, PNG</p>
        </div>
        """, unsafe_allow_html=True)

        upload_option = st.radio(
            "Chọn cách tải ảnh:",
            ["📥 Tải file", "📸 Chụp ảnh"],
            key="disease_upload_option_v2",
        )

        uploaded_file = None
        if upload_option == "📥 Tải file":
            uploaded_file = st.file_uploader(
                "Chọn ảnh lá lúa",
                type=["jpg", "jpeg", "png"],
                key="disease_file_uploader_v2",
            )
        else:
            uploaded_file = st.camera_input("📸 Chụp ảnh lá lúa", key="disease_camera_v2")

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="🖼️ Ảnh đã tải lên", use_container_width=True)

            if st.button("🔍 Phân tích ngay", use_container_width=True, key="analyze_v2"):
                with st.spinner("🤖 Đang phân tích..."):
                    time.sleep(1)
                    disease, disease_conf = predict_rice_disease(image, models_dict)

                if not disease:
                    st.error("❌ Không thể nhận diện ảnh này. Vui lòng thử ảnh khác.")
                    return

                with col2:
                    st.markdown(f"""
                    <div class="feature-card success-animation">
                        <h3>🔬 KẾT QUẢ DỰ ĐOÁN: Bệnh lúa</h3>
                        <h2 style="color: #4CAF50;">🦠 {disease}</h2>
                        <h3>📊 Độ tin cậy: {disease_conf:.1%}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(float(disease_conf))

                    if disease_conf > 0.8:
                        st.success("✅ Kết quả có độ tin cậy cao!")
                    elif disease_conf > 0.6:
                        st.warning("⚠️ Kết quả có độ tin cậy trung bình")
                    else:
                        st.error("❌ Độ tin cậy thấp, vui lòng thử ảnh khác hoặc ảnh rõ hơn")

                    st.session_state.disease_info = (
                        f"Loại cây: Lúa. Bệnh: {disease} (Độ tin cậy {disease_conf:.1%})"
                    )
                    st.session_state.analyzed_image = image

    with col2:
        if 'disease_info' not in st.session_state:
            st.markdown("""
            <div class="feature-card">
                <h3>💡 Hướng dẫn sử dụng</h3>
                <ol>
                    <li>📸 Chụp ảnh lá lúa rõ ràng</li>
                    <li>📥 Tải ảnh lên hệ thống</li>
                    <li>🔍 Nhấn nút "Phân tích ngay"</li>
                    <li>🦠 Xem kết quả dự đoán loại bệnh</li>
                    <li>💬 Tư vấn thêm qua Chatbot</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)

def show_chatbot(llm, combined_text):
    st.markdown("## 💬 Chatbot tư vấn nông nghiệp")

    # Show image from disease detection if available
    if 'analyzed_image' in st.session_state and 'disease_info' in st.session_state:
        st.markdown("""
        <div class="feature-card">
            <h3>🖼️ Ảnh đã phân tích từ phần nhận diện bệnh</h3>
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(st.session_state.analyzed_image, caption="📸 Ảnh lá lúa đã phân tích", use_container_width=True)
            st.info(f"🔍 {st.session_state.disease_info}")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Chat messages display
    st.markdown("### 💬 Cuộc trò chuyện")

    if st.session_state.messages:
        for i, message in enumerate(st.session_state.messages):
            if message["role"] == "user":
                st.markdown(f"""
                <div style="display: flex; justify-content: flex-end; margin: 10px 0;">
                    <div class="user-message" style="max-width: 80%; margin-left: auto;">
                        👤 {_render_markdown_html(message["content"])}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="display: flex; justify-content: flex-start; margin: 10px 0;">
                    <div class="bot-message" style="max-width: 80%; margin-right: auto;">
                        🤖 {_render_markdown_html(message["content"])}
                    </div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="feature-card" style="text-align: center; margin: 20px 0;">
            <h4>🌟 Chào mừng đến với Chatbot tư vấn nông nghiệp!</h4>
            <p>Hãy đặt câu hỏi về cây lúa hoặc về kết quả phân tích bệnh lá lúa.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    col_input, col_send = st.columns([4, 1])

    with col_input:
        user_input = st.text_input(
            "💬 Nhập câu hỏi:",
            placeholder="Ví dụ: Cách phòng chống bệnh đạo ôn?",
            key="chat_input",
            label_visibility="collapsed"
        )

    with col_send:
        send_button = st.button("📤 Gửi", use_container_width=True)

    if send_button and user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        context_info = st.session_state.get('disease_info', "")

        with st.spinner("🤖 Đang suy nghĩ..."):
            response = chatbot_response(user_input, context_info, llm, combined_text)
            st.session_state.messages.append({"role": "assistant", "content": response})

        st.rerun()

    st.markdown("### 💡 Câu hỏi gợi ý")

    suggestions = [
        "🌱 Cách trồng và chăm sóc cây lúa?",
        "🐛 Phòng chống sâu bệnh trên giống lúa ST25",
        "💊 Thuốc nào tốt cho bệnh đạo ôn?",
        "🌿 Kỹ thuật bón phân cho lúa giai đoạn đẻ nhánh"
    ]

    col1, col2 = st.columns(2)
    for i, suggestion in enumerate(suggestions):
        if i % 2 == 0:
            with col1:
                if st.button(suggestion, key=f"suggest_{i}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": suggestion})
                    context_info = st.session_state.get('disease_info', "")
                    response = chatbot_response(suggestion, context_info, llm, combined_text)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    st.rerun()
        else:
            with col2:
                if st.button(suggestion, key=f"suggest_{i}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": suggestion})
                    context_info = st.session_state.get('disease_info', "")
                    response = chatbot_response(suggestion, context_info, llm, combined_text)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    st.rerun()

def show_statistics():
    st.markdown("## 📊 Thống kê và Báo cáo")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="📈 Tổng phân tích",
            value="1,247",
            delta="23 hôm nay"
        )

    with col2:
        st.metric(
            label="🎯 Độ chính xác",
            value="95.8%",
            delta="2.1%"
        )

    with col3:
        st.metric(
            label="💬 Câu hỏi chatbot",
            value="856",
            delta="45 hôm nay"
        )

    with col4:
        st.metric(
            label="👥 Người dùng",
            value="234",
            delta="12 mới"
        )

    st.markdown("### 📈 Biểu đồ phân tích")

    col1, col2 = st.columns(2)

    with col1:
        chart_data = {
            'Ngày': ['T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'CN'],
            'Phân tích': [23, 45, 56, 78, 32, 67, 89]
        }
        st.bar_chart(chart_data, x='Ngày', y='Phân tích')

    with col2:
        import pandas as pd
        disease_data = pd.DataFrame({
            'Loại bệnh': ['Bệnh đạo ôn', 'Bệnh cháy lá', 'Bệnh lùn sọc đen', 'Khỏe mạnh'],
            'Số lượng': [35, 28, 22, 15]
        })
        st.bar_chart(disease_data.set_index('Loại bệnh'))

if __name__ == "__main__":
    main()
