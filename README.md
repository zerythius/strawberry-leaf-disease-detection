# 🍓 Strawberry Leaf Disease Detection

A Convolutional Neural Network (CNN) model converted to **TensorFlow Lite (`.tflite`)** and deployed via **Streamlit** to classify strawberry leaf diseases. This project was developed as part of the **KSM RISTEK UIN Walisongo** member selection workshop and supports agricultural research in **Ngesrepbalong Village**.

---

## 📌 Overview
Early detection of leaf diseases helps strawberry farmers prevent crop loss and reduce unnecessary pesticide use. This system takes an image of a strawberry leaf, runs lightweight inference using a `.tflite` model, and predicts the leaf condition along with confidence scores.

## 🏷️ Target Classes
*(Sesuaikan daftar kelas di bawah ini dengan kelas pada dataset modelmu)*
- **Healthy** (Daun Sehat)
- **Leaf Scorch** (Hawar Daun)
- **Angular Leafspot** (Bercak Daun Bersudut)
- **Leaf Spot / Powdery Mildew** *(hapus atau ubah jika tidak termasuk dalam dataset)*

---

## 🛠️ Tech Stack
- **Deep Learning:** TensorFlow / Keras (CNN Architecture)
- **Edge Deployment:** TensorFlow Lite (`.tflite`)
- **Web Interface:** Streamlit
- **Language:** Python 3.x

---

## 📂 Repository Structure
```text
strawberry-leaf-disease-detection/
├── stroberi/               # Model files (.tflite / .h5) and supporting assets
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── LICENSE                 # Project license
└── README.md               # Project documentation
