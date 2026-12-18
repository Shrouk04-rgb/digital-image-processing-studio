# 🖼️ Digital Image Processing Studio

An interactive web application built with Python and Streamlit that allows users to upload images, apply different digital image processing techniques, visualize results, and download processed images.

## 🚀 Project Overview

Digital Image Processing Studio provides an easy-to-use interface for exploring image processing techniques across different categories, including basic processing, spatial filtering, edge detection, image segmentation, and frequency domain operations.

The application combines image processing algorithms with an interactive web interface to make experimenting with images simple and accessible.

## ✨ Features

- Upload images in JPG, JPEG, PNG, and BMP formats.
- Apply multiple image processing techniques.
- Adjust processing parameters interactively.
- Compare original and processed images side by side.
- Visualize Fourier magnitude spectrum.
- Download processed images in PNG format.
- User-friendly interface with organized processing categories.

## 🧠 Implemented Techniques

### 1. Basic Image Processing
- Grayscale Conversion
- Brightness Adjustment
- Contrast Stretching
- Gamma Correction
- Binary Thresholding

### 2. Spatial Filtering
- Average Filter
- Median Filter
- Gaussian Filter
- Sharpen Filter
- Salt & Pepper Noise

### 3. Edge Detection & Segmentation
- Sobel Edge Detection
- Laplacian Edge Detection
- Edge-Based Segmentation
- KNN Color Segmentation

### 4. Frequency Domain
- Fourier Transform
- Ideal Low Pass Filter
- Ideal High Pass Filter
- Gaussian Low Pass Filter
- Gaussian High Pass Filter
- Butterworth Low Pass Filter
- Butterworth High Pass Filter

The implementation also includes a frequency-filtering utility used to apply the generated frequency masks.

## 🛠️ Technologies Used

- **Python** – Core programming language.
- **Streamlit** – Interactive web application interface.
- **NumPy** – Numerical and array operations.
- **SciPy** – Scientific computing and image processing.
- **Scikit-learn** – KNN and K-Means algorithms.
- **Pillow (PIL)** – Image loading and manipulation.

## 📂 Project Structure

```text
digital-image-processing-studio/
│
├── app.py
├── image_processing.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Shrouk04-rgb/digital-image-processing-studio.git
```

### 2. Navigate to the project directory

```bash
cd digital-image-processing-studio
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🖥️ How to Use

1. Launch the application.
2. Upload an image.
3. Select a processing category from the sidebar.
4. Choose an image processing technique.
5. Adjust parameters when available.
6. Apply the selected operation.
7. View and download the processed image.

## 🎯 Project Objectives

- Understand fundamental digital image processing concepts.
- Implement image processing algorithms using Python.
- Explore spatial and frequency domain techniques.
- Build an interactive application for practical experimentation.

## 👩‍💻 Author

**Shrouk A Fadel**

GitHub: [@Shrouk04-rgb](https://github.com/Shrouk04-rgb)

---

*Developed as a practical Digital Image Processing project.*
