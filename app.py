
import streamlit as st
import numpy as np
import image_processing as ip
from PIL import Image
from io import BytesIO

# ---------- Page Configuration ----------
st.set_page_config(
    page_title="Digital Image Processing Studio",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Custom CSS ----------
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f7f9fc 0%, #edf2f9 100%);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* Header */
.hero {
    background: linear-gradient(120deg, #172554, #1e40af, #2563eb);
    padding: 35px 40px;
    border-radius: 20px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 10px 30px rgba(30, 64, 175, 0.15);
}

.hero h1 {
    color: white;
    font-size: 35px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #dbeafe;
    font-size: 16px;
    margin-bottom: 0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}

section[data-testid="stSidebar"] h2 {
    color: #172554;
    font-weight: 800;
}

/* Section headings */
.section-title {
    color: #172554;
    font-size: 21px;
    font-weight: 700;
    margin: 15px 0;
}

/* Upload area */
div[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #93c5fd;
    border-radius: 16px;
    padding: 15px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(120deg, #1d4ed8, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #1e40af;
    color: white;
    border: none;
    transform: translateY(-2px);
}

/* Download button */
.stDownloadButton > button {
    background: #059669;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
}

.stDownloadButton > button:hover {
    background: #047857;
    color: white;
    border: none;
}

/* Images */
div[data-testid="stImage"] {
    background: white;
    padding: 10px;
    border-radius: 14px;
}

/* Info messages */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ---------- Hero Header ----------
st.markdown("""
<div class="hero">
    <h1>🖼️ Digital Image Processing Studio</h1>
    <p>Explore, process, and transform images using powerful digital image processing techniques.</p>
</div>
""", unsafe_allow_html=True)


# ---------- Helper Functions ----------

def to_uint8(image):
    image = np.asarray(image)

    if image.dtype == np.uint8:
        return image

    image = np.nan_to_num(image)

    if image.min() >= 0 and image.max() <= 255:
        return np.clip(image, 0, 255).astype(np.uint8)

    image = image - image.min()

    if image.max() > 0:
        image = image / image.max() * 255

    return np.clip(image, 0, 255).astype(np.uint8)


def make_download(image):
    image = to_uint8(image)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def show_result(original, result, title="Processed Image"):
    result = to_uint8(result)

    st.markdown("---")
    st.markdown(
        '<div class="section-title">📊 Processing Results</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🖼️ Original Image")
        st.image(original, use_container_width=True)

    with col2:
        st.subheader(f"✨ {title}")
        st.image(result, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.download_button(
        "⬇️ Download Processed Image",
        data=make_download(result),
        file_name="processed_image.png",
        mime="image/png"
    )


# ---------- Sidebar ----------

st.sidebar.markdown("# ⚙️ Processing Studio")
st.sidebar.caption("Choose a category and processing technique.")

st.sidebar.markdown("---")

categories = {
    "Basic Processing": [
        "Grayscale Conversion",
        "Brightness Adjustment",
        "Contrast Stretching",
        "Gamma Correction",
        "Binary Thresholding"
    ],
    "Spatial Filtering": [
        "Average Filter",
        "Median Filter",
        "Gaussian Filter",
        "Sharpen Filter",
        "Salt & Pepper Noise"
    ],
    "Edge Detection & Segmentation": [
        "Sobel Edge Detection",
        "Laplacian Edge Detection",
        "Edge-Based Segmentation",
        "KNN Color Segmentation"
    ],
    "Frequency Domain": [
        "Fourier Transform",
        "Ideal Low Pass Filter",
        "Ideal High Pass Filter",
        "Gaussian Low Pass Filter",
        "Gaussian High Pass Filter",
        "Butterworth Low Pass Filter",
        "Butterworth High Pass Filter"
    ]
}

category = st.sidebar.selectbox(
    "📂 Processing Category",
    list(categories.keys())
)

operation = st.sidebar.selectbox(
    "🔧 Select Technique",
    categories[category]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 About the Studio")
st.sidebar.caption(
    "A collection of 22 image processing techniques "
    "covering spatial and frequency domain operations."
)


# ---------- Main Application ----------

st.markdown(
    '<div class="section-title">📤 Upload Your Image</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload an image to get started. Then select your preferred "
    "processing technique from the sidebar."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "bmp"]
)


if uploaded_file is not None:

    pil_image = Image.open(uploaded_file).convert("RGB")
    rgb_image = np.array(pil_image)
    gray_image = ip.grayscale_conversion(rgb_image)

    st.success("Image uploaded successfully!")

    st.write(
        f"**Image dimensions:** {rgb_image.shape[1]} × {rgb_image.shape[0]}"
    )

    st.divider()

    # Basic Processing

    if operation == "Grayscale Conversion":
        result = ip.grayscale_conversion(rgb_image)
        show_result(rgb_image, result)

    elif operation == "Brightness Adjustment":
        beta = st.slider("Brightness", -100, 100, 30)

        if st.button("Apply"):
            result = ip.adjust_brightness(rgb_image, beta)
            show_result(rgb_image, result)

    elif operation == "Contrast Stretching":
        result = ip.contrast_stretching(rgb_image)
        show_result(rgb_image, result)

    elif operation == "Gamma Correction":
        gamma = st.slider("Gamma Value", 0.1, 3.0, 1.5, 0.1)

        if st.button("Apply"):
            result = ip.gamma_correction(rgb_image, gamma)
            show_result(rgb_image, result)

    elif operation == "Binary Thresholding":
        threshold = st.slider("Threshold", 0, 255, 128)
        result = ip.binary_thresholding(gray_image, threshold)
        show_result(rgb_image, result)

    # Spatial Filtering

    elif operation == "Average Filter":
        result = ip.average_filter(gray_image)
        show_result(rgb_image, result)

    elif operation == "Median Filter":
        result = ip.median_filter(gray_image)
        show_result(rgb_image, result)

    elif operation == "Gaussian Filter":
        result = ip.gaussian_filter(gray_image)
        show_result(rgb_image, result)

    elif operation == "Sharpen Filter":
        result = ip.sharpen_filter(gray_image)
        show_result(rgb_image, result)

    elif operation == "Salt & Pepper Noise":
        amount = st.slider("Noise Amount", 0.01, 0.20, 0.05, 0.01)

        if st.button("Apply"):
            result = ip.add_salt_pepper_noise(gray_image, amount)
            show_result(rgb_image, result)

    # Edge Detection & Segmentation

    elif operation == "Sobel Edge Detection":
        result = ip.sobel_filter(gray_image)
        show_result(rgb_image, result)

    elif operation == "Laplacian Edge Detection":
        result = ip.laplacian_filter(gray_image)
        show_result(rgb_image, result)

    elif operation == "Edge-Based Segmentation":
        threshold = st.slider("Segmentation Threshold", 0, 255, 80)
        result = ip.edge_based_segmentation(gray_image, threshold)
        show_result(rgb_image, result)

    elif operation == "KNN Color Segmentation":
        n_colors = st.slider("Number of Colors", 2, 8, 3)
        k = st.slider("K Neighbors", 1, 10, 5)

        if st.button("Apply"):
            result = ip.knn_color_segmentation(
                rgb_image,
                n_colors=n_colors,
                k=k
            )
            show_result(rgb_image, result)

    # Frequency Domain

    elif operation == "Fourier Transform":
        f_shift, magnitude = ip.fourier_transform(gray_image)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🖼️ Original Image")
            st.image(rgb_image, use_container_width=True)

        with col2:
            st.subheader("📡 Fourier Magnitude Spectrum")
            st.image(
                to_uint8(magnitude),
                clamp=True,
                use_container_width=True
            )

    elif operation in [
        "Ideal Low Pass Filter",
        "Ideal High Pass Filter",
        "Gaussian Low Pass Filter",
        "Gaussian High Pass Filter",
        "Butterworth Low Pass Filter",
        "Butterworth High Pass Filter"
    ]:

        cutoff = st.slider("Cutoff Frequency", 5, 100, 30)

        order = 2

        if "Butterworth" in operation:
            order = st.slider("Filter Order", 1, 5, 2)

        if st.button("Apply Filter"):

            f_shift, magnitude = ip.fourier_transform(gray_image)

            if operation == "Ideal Low Pass Filter":
                mask = ip.ideal_low_pass_filter(gray_image, cutoff)

            elif operation == "Ideal High Pass Filter":
                mask = ip.ideal_high_pass_filter(gray_image, cutoff)

            elif operation == "Gaussian Low Pass Filter":
                mask = ip.gaussian_low_pass_filter(gray_image, cutoff)

            elif operation == "Gaussian High Pass Filter":
                mask = ip.gaussian_high_pass_filter(gray_image, cutoff)

            elif operation == "Butterworth Low Pass Filter":
                mask = ip.butterworth_low_pass_filter(
                    gray_image, cutoff, order
                )

            else:
                mask = ip.butterworth_high_pass_filter(
                    gray_image, cutoff, order
                )

            result = ip.apply_frequency_filter(f_shift, mask)
            show_result(rgb_image, result)

else:
    st.info("👆 Upload an image to get started.")
