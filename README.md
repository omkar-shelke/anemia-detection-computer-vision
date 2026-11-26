# 🩸 Anemia Detection Using Computer Vision

### Deep Learning | OpenCV | TensorFlow | MobileNetV2 | Streamlit

## 📌 Project Overview

This project uses Computer Vision and Deep Learning to classify eye conjunctiva images into two categories:

- **Anaemia (Class 1)**
- **Normal (Class 0)**

The project uses Transfer Learning with the pre-trained MobileNetV2 architecture to extract image features and perform binary image classification.

The objective is to explore how computer vision techniques can be applied to medical-image classification.

## 🎯 Project Objectives

- Process and prepare eye conjunctiva images using OpenCV.
- Perform image resizing and normalization.
- Apply image augmentation to improve training diversity.
- Build a deep learning classification model using MobileNetV2.
- Evaluate model performance using classification metrics.
- Develop an interactive image classification application using Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Pandas | Data handling |
| TensorFlow / Keras | Deep learning |
| MobileNetV2 | Transfer learning |
| Matplotlib | Data visualization |
| Scikit-learn | Model evaluation |
| Streamlit | Web application |
| Jupyter Notebook | Model development |

## 📂 Project Structure

```text
anemia_detection_dl/
│
├── dataset/
│   └── Image Dataset
│
├── notebook/
│   └── Anemia_detection.ipynb
│
├── models/
│   └── anemia_mobilenetv2.keras
│
├── outputs/
│   └── reports/
│       └── test_predictions.csv
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

*The dataset and trained model are kept locally and are not included in this GitHub repository.*

## 🔄 Project Workflow

### 1. Data Collection
Used the Palpebral Conjunctiva image dataset containing two image classes: Anaemia and Normal.

### 2. Image Preprocessing
- Loaded images using OpenCV.
- Resized images to 224 × 224 pixels.
- Converted pixel values into normalized values between 0 and 1.
- Assigned numerical labels to image classes.

### 3. Data Splitting
Divided the dataset into:
- Training set: 70%
- Testing set: Approximately 19.5%
- Validation set: Approximately 10.5%

### 4. Data Augmentation
Applied:
- Rotation
- Zoom
- Width shifting
- Height shifting
- Horizontal flipping

### 5. Model Development

Used MobileNetV2 with ImageNet pre-trained weights as a frozen feature extractor.

**Model architecture:**
- Input layer: 224 × 224 × 3
- MobileNetV2 feature extractor
- Rescaling layer
- Dense output layer
- Softmax activation with two output classes

### 6. Model Training
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Epochs: 10
- Evaluation: Accuracy and validation loss

### 7. Model Evaluation
Evaluated the model using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### 8. Web Application
Developed an interactive Streamlit application that allows users to upload an image and view the model's predicted class and confidence score.

## 🚀 How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/omkar-shelke/anemia-detection-computer-vision.git
```

### Step 2: Navigate to the project directory

```bash
cd anemia-detection-computer-vision
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Add required files

Place the original dataset in the `dataset/` folder and your trained model at:

```text
models/anemia_mobilenetv2.keras
```

### Step 5: Run the Streamlit application

```bash
streamlit run app.py
```

## 📊 Model Results

The initial 10-epoch training run achieved:

- Training accuracy: 97.66%
- Validation accuracy: 95%

These are training-run observations, not independent proof of clinical performance. Add your final test accuracy, precision, recall and F1-score after evaluation.

## 🔮 Future Improvements

- Increase dataset size and diversity.
- Apply stratified data splitting and cross-validation.
- Experiment with additional CNN architectures.
- Improve model generalization.
- Add more comprehensive evaluation.
- Explore explainable AI techniques such as Grad-CAM.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is not clinically validated and must not be used to diagnose anemia or make medical decisions.

## 👨‍💻 Author

**Omkar Shelke**

Data Science Graduate | Python | SQL | Power BI | Machine Learning

- GitHub: [omkar-shelke](https://github.com/omkar-shelke)

---

⭐ If you find this project interesting, feel free to explore the repository!
