import streamlit as st
import requests

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="TruthLens AI",
    page_icon="🛡",
    layout="wide"
)

# ======================================
# TITLE
# ======================================

st.title("🛡 TruthLens AI")
st.subheader("AI-Powered Misinformation Detection System")

# ======================================
# SIDEBAR
# ======================================

menu = st.sidebar.selectbox(
    "Choose Module",
    [
        "Fake News Detection",
        "Image Detection"
    ]
)

# ======================================
# FAKE NEWS DETECTION
# ======================================

if menu == "Fake News Detection":

    st.header("📰 Fake News Detector")

    news_text = st.text_area(
        "Enter News Text",
        height=200
    )

    if st.button("Analyze News"):

        payload = {
            "text": news_text
        }

        response = requests.post(
            "http://127.0.0.1:8000/fake-news/predict",
            json=payload
        )

        result = response.json()

        st.success("Analysis Completed")

        st.metric(
            "Confidence Score",
            f"{result['confidence']}%"
        )

        st.write("### Prediction")
        st.info(result["label"])

        st.write("### Explanation")
        st.write(result["explanation"])

# ======================================
# IMAGE DETECTION
# ======================================

elif menu == "Image Detection":

    st.header("🖼 AI Image Detector")

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        st.image(uploaded_file)

        if st.button("Analyze Image"):

            files = {
                "file": uploaded_file.getvalue()
            }

            response = requests.post(
                "http://127.0.0.1:8000/image/detect",
                files=files
            )

            result = response.json()

            st.success("Analysis Completed")

            st.metric(
                "Confidence Score",
                f"{result['confidence']}%"
            )

            st.write("### Prediction")
            st.info(result["prediction"])