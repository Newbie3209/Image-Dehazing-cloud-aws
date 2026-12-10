import streamlit as st
import torch
import numpy as np
from PIL import Image
import torchvision
import lightdehazeNet
import base64
from io import BytesIO
import streamlit.components.v1 as components
import os
import boto3

# ------------------------
# Helper Functions
# ------------------------
def pil_to_base64(img):
    buffer = BytesIO()
    img.save(buffer, format="JPEG")
    img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return img_str

SAGEMAKER_OPTION = "SageMaker endpoint (cloud-trained)"
ENDPOINT_NAME = os.environ.get("DEHAZE_ENDPOINT", "dehaze-endpoint")
AWS_REGION = os.environ.get("AWS_REGION", "ap-south-1")
MAX_SIDE = int(os.environ.get("DEHAZE_MAX_SIDE", "1600"))  # keeps payload under SageMaker's 6 MB limit

LOCAL_MODELS = {
    "Reside-6K - RGB": "trained_weights/trained_LDNet_final.pth",
    "Synthetic - RGB": "trained_weights/Epoch30.pth",
}


def available_models():
    """SageMaker first, then only the local models whose weights are actually present."""
    return [SAGEMAKER_OPTION] + [name for name, path in LOCAL_MODELS.items() if os.path.exists(path)]


@st.cache_resource
def get_sagemaker_client():
    return boto3.client("sagemaker-runtime", region_name=AWS_REGION)


@st.cache_resource
def load_model(model_choice):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = lightdehazeNet.LightDehaze_Net().to(device)
    model.load_state_dict(torch.load(LOCAL_MODELS[model_choice], map_location=device))
    model.eval()
    return model, device


def dehaze_local(input_image, model, device):
    hazy_image = np.asarray(input_image) / 255.0
    hazy_image = torch.from_numpy(hazy_image).float().permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(hazy_image)
    output = output.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((output * 255).round().astype(np.uint8))


def dehaze_sagemaker(input_image):
    img = input_image.copy()
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    resp = get_sagemaker_client().invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/x-image",
        Accept="image/png",
        Body=buf.getvalue(),
    )
    return Image.open(BytesIO(resp["Body"].read())).convert("RGB")


def dehaze_image(input_image, model_choice):
    if model_choice == SAGEMAKER_OPTION:
        return dehaze_sagemaker(input_image)
    model, device = load_model(model_choice)
    return dehaze_local(input_image, model, device)

# ------------------------
# Streamlit App Layout
# ------------------------
st.set_page_config(page_title="AI Image Dehazer", page_icon="🌫️", layout="wide")

st.title("🌫️ AI Image Dehazer")
st.markdown("Upload a hazy image and explore the model visualization.")

# --- Tabs Layout ---
tab1, tab2 = st.tabs(["🖼️ Dehaze Image", "🧠 Model Visualization"])

# ------------------------
# Tab 1: Image Dehazing
# ------------------------
with tab1:
    model_choice = st.selectbox(
    "🧠 Select Dehazing Model",
    available_models(),
    index=0
)
    uploaded_file = st.file_uploader("📤 Upload a hazy image", type=["jpg", "jpeg", "png"])

    st.markdown("""
        <style>
            .image-container {
                display: flex;
                justify-content: center;
                align-items: center;
                height: 350px;
                width: 100%;
                border-radius: 12px;
                border: 1px solid #e6e6e6;
                box-shadow: 0 2px 8px rgba(0,0,0,0.08);
                background-color: #fafafa;
                overflow: hidden;
            }
            .image-container img {
                max-height: 100%;
                width: auto;
                object-fit: contain;
            }
        </style>
    """, unsafe_allow_html=True)

    if uploaded_file is not None:
        input_image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown("### 🌁 Original Hazy Image")
            st.markdown(f"""
                <div class="image-container">
                    <img src="data:image/jpeg;base64,{pil_to_base64(input_image)}"/>
                </div>
            """, unsafe_allow_html=True)

        if st.button("✨ Dehaze Image"):
            with st.spinner("Dehazing in progress... please wait..."):
                try:
                    output_image = dehaze_image(input_image, model_choice)
                except Exception as e:
                    st.error(f"Dehazing failed: {e}")
                    st.stop()

            with col2:
                st.markdown("### 🌤️ Dehazed Image")
                st.markdown(f"""
                    <div class="image-container">
                        <img src="data:image/jpeg;base64,{pil_to_base64(output_image)}"/>
                    </div>
                """, unsafe_allow_html=True)

            # Download option
            dl_buf = BytesIO()
            output_image.save(dl_buf, format="JPEG", quality=95)
            st.download_button(
                label="💾 Download Dehazed Image",
                data=dl_buf.getvalue(),
                file_name="dehazed_output.jpg",
                mime="image/jpeg",
            )
    else:
        st.info("👆 Upload a hazy image to get started.")

# ------------------------
# Tab 2: Model Visualization
# ------------------------
with tab2:
    st.markdown("### 🧩 LightDehazeNet Visualization")
    st.markdown("Below is an interactive visualization of the model’s architecture and working.")

    # Load and display HTML content (exp.html)
    try:
        with open("exp.html", "r", encoding="utf-8") as f:
            html_data = f.read()
        components.html(html_data, height=900, scrolling=True)
    except FileNotFoundError:
        st.info("Model visualization isn't included in this build.")
