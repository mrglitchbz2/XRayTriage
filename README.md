# 🩻 X-Ray Triage, Calibrated
### AI-Powered Chest X-Ray Analysis & Selective Pneumonia Triage

<p align="center">
  <strong>A Deep Learning Research Project for Chest X-Ray Classification, Probability Calibration, and Uncertainty-Aware Medical Triage.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-orange?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/Model-ResNet--18-green" alt="ResNet">
  <img src="https://img.shields.io/badge/Deployment-ONNX-purple" alt="ONNX">
  <img src="https://img.shields.io/badge/Interface-Streamlit-red?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Platform-Windows-lightgrey?logo=windows" alt="Windows">
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-yellow" alt="Research Prototype">
</p>

---

## 📌 Overview

**X-Ray Triage, Calibrated** is an AI-powered chest X-ray analysis application designed to classify chest radiographs into two dataset-defined categories: **Normal** and **Pneumonia**.

Built using a fine-tuned ResNet-18 deep learning architecture, the system analyzes uploaded chest X-ray images and estimates the probability of pneumonia.

Unlike conventional binary classification systems that always produce a prediction, this project implements **uncertainty-aware selective prediction**. When the model is uncertain, it abstains from making a classification and recommends review by a radiologist.

The application also incorporates temperature-based probability calibration, Class Activation Mapping (CAM) visualization, model reliability evaluation, and PDF report generation.

The project provides two interfaces:

- 🌐 **Web Application:** Interactive Streamlit-based interface.
- 🖥️ **Windows Desktop Application:** Native desktop GUI with image analysis and PDF export.

> ⚠️ **Disclaimer:** This is an educational and research prototype, not a clinically validated medical device. It must not be used to diagnose pneumonia, rule out disease, or make medical decisions.

---

## ✨ Key Features

### 1. AI-Powered Chest X-Ray Classification
- Uses a fine-tuned ResNet-18 convolutional neural network.
- Analyzes chest X-ray images for pneumonia-associated patterns.
- Supports Normal and Pneumonia classification.
- Uses ONNX Runtime for efficient CPU-based inference.

### 2. Probability Calibration
- Implements Temperature Scaling.
- Converts raw model logits into calibrated probability estimates.
- Uses a temperature parameter optimized on validation data.
- Helps evaluate the reliability of model confidence scores.

### 3. Uncertainty-Aware Selective Prediction

One of the key features of this project is its ability to abstain from making predictions when confidence is insufficient.

The system uses three decision categories:

| Pneumonia Probability | Triage Result | Action |
|---|---|---|
| ≤ 20% | Likely Normal | Refer to the model's low-probability category |
| 20%–80% | Unsure | Recommend radiologist review |
| ≥ 80% | Likely Pneumonia | Refer for professional assessment |

The thresholds are configurable through the calibration configuration file.

### 4. Explainability Visualization
- Generates a Class Activation Map (CAM).
- Highlights image regions contributing to the model's classification score.
- Displays a heatmap overlay alongside the processed X-ray.
- Provides a visual interpretation aid for model behavior.

### 5. Interactive Web Application
- Upload chest X-ray images.
- Select bundled example images.
- View prediction and pneumonia probability.
- Inspect activation heatmaps.
- Explore model reliability metrics.
- Read dataset information and model limitations.

### 6. Native Windows Desktop Application
- Standalone desktop interface.
- Upload and analyze X-ray images.
- Select bundled example images.
- Load a compatible ONNX model.
- View classification results and heatmaps.
- Save analysis reports as PDF.
- Print generated reports.

### 7. Model Evaluation Dashboard

Includes evaluation metrics such as:

- AUROC
- Accuracy
- Sensitivity
- Specificity
- F1 Score
- Expected Calibration Error (ECE)
- Brier Score
- Negative Log-Likelihood (NLL)
- Selective Prediction Coverage

### 8. Privacy-Focused Processing
- Uploaded images are processed in memory.
- The application does not intentionally store or log uploaded images.
- No external image-processing API is required for inference.

---

## 🖥️ Application Preview


## Videos
https://youtu.be/LREDzeDAiKY

### Model Reliability

![Application Screenshot](Captures/2.png)

![Application Screenshot](Captures/4.png)

![Application Screenshot](Captures/5.png)
### Selective Prediction Coverage

![Application Screenshot](Captures/3.png)

---

## ⚙️ System Architecture

The application follows a modular machine-learning inference pipeline.

```text
          CHEST X-RAY IMAGE
                  |
                  v
          IMAGE PREPROCESSING
                  |
        Grayscale Conversion
          Center Square Crop
            Resize 128x128
                  |
                  v
            RESNET-18
          DEEP LEARNING MODEL
                  |
          +-------+-------+
          |               |
          v               v
      Raw Logit       CAM Feature Map
          |
          v
    TEMPERATURE SCALING
          |
          v
  CALIBRATED PROBABILITY
          |
          v
    SELECTIVE TRIAGE
          |
     +----+-----+
     |    |     |
     v    v     v
   NORMAL UNSURE PNEUMONIA
     |    |     |
     +----+-----+
          |
          v
     FINAL OUTPUT
          |
   Prediction + Probability
        CAM Heatmap
       Optional PDF
```

### Model Details

| Component | Implementation |
|---|---|
| Architecture | ResNet-18 |
| Pretrained Weights | ImageNet |
| Training Dataset | PneumoniaMNIST |
| Classification Task | Binary Classification |
| Input Resolution | 128 × 128 |
| Input Channels | 1 (Grayscale) |
| Output | Pneumonia Logit + CAM |
| Calibration | Temperature Scaling |
| Calibration Temperature | 2.892094 |
| Triage Thresholds | 0.20 and 0.80 |
| Deployment Format | ONNX |
| Inference Engine | ONNX Runtime |
| Execution Provider | CPU |

---

## 📊 Model Performance

The following metrics are taken from the project's held-out test evaluation.

**Test Dataset:** 256 chest X-ray images.

### Overall Classification Performance

| Metric | Test Result |
|---|---:|
| AUROC | **96.93%** |
| Accuracy | **76.56%** |
| Sensitivity | **61.69%** |
| Specificity | **99.02%** |
| F1 Score | **76.00%** |
| Expected Calibration Error | 0.2960 |
| Brier Score | 0.1700 |
| Negative Log-Likelihood | 0.5179 |

### Selective Prediction Performance

| Metric | Result |
|---|---:|
| Total Test Images | 256 |
| Automatically Answered | 33 |
| Referred for Review | 223 |
| Prediction Coverage | 12.89% |
| Accuracy on Answered Cases | 96.97% |
| Likely Normal Answers | 33 |
| Likely Pneumonia Answers | 0 |

**Important interpretation:**

The 96.97% selective accuracy applies only to the 33 automatically answered test cases. It is not the overall model accuracy or pneumonia detection sensitivity.

The model referred most test images for human review. These results demonstrate the conservative behavior of the selected triage thresholds, not clinical effectiveness.

All results are experimental and limited to the evaluated dataset.

---

## 🚀 Getting Started

You can use the application in two ways:

1. Run the Streamlit web application.
2. Run the Windows desktop application.

### Option 1: Run the Web Application

#### Prerequisites

- Python 3.10 or newer.
- pip package manager.
- Git.
- Compatible ONNX model file.

#### Step 1: Clone the Repository

```bash
git clone https://github.com/mrglitchbz2/XRayTriage
```

Navigate into the project directory:

```bash
cd XRayTriage
```

#### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

#### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

#### Step 4: Add the ONNX Model

Ensure the following files exist:

```text
artifacts/
├── triage.onnx
├── calibration.json
└── metrics.json
```

The ONNX model must be the actual trained model, not an empty placeholder.

#### Step 5: Launch the Application

```bash
streamlit run streamlit_app.py
```

The application will start in your default browser.

---

### Option 2: Run the Windows Desktop Application

The project also provides a native Windows desktop interface.

#### Run from Python Source

Install desktop dependencies:

```bash
pip install -r requirements.txt
```

```bash
pip install -r requirements-desktop.txt
```

Launch the desktop application:

```bash
python desktop_gui.py
```

#### Run the Standalone EXE

You can also use the prebuilt Windows executable without manually installing Python or the project dependencies.

1. Open the GitHub repository.
2. Navigate to the **Releases** section.
3. Download the latest Windows desktop release.
4. Extract the downloaded archive if it is packaged as ZIP.
5. Open `XRayTriage.exe` (or the executable name specified in the release).
6. Upload a chest X-ray or select a bundled example.
7. Click **Analyze Image**.
8. View the prediction, probability and heatmap.
9. Export the result using the PDF report option.

> Make sure the release includes the required ONNX model and calibration configuration, either bundled inside the executable package or supplied as companion files. Follow the instructions attached to the particular release.

---

## 🧪 How to Use the Application

### Step 1: Launch

Open the Streamlit application or Windows desktop software.

### Step 2: Select an X-Ray Image

Choose an available example image or upload a chest X-ray image.

Supported upload formats:

- PNG
- JPG
- JPEG

The application expects a frontal chest X-ray image.

### Step 3: Analyze

The image is automatically preprocessed and passed through the ONNX inference pipeline.

### Step 4: Review Results

The application displays:

- Predicted triage category.
- Calibrated pneumonia probability.
- Processed X-ray image.
- Class Activation Map heatmap.
- Additional model information.

### Step 5: Export the Report

In the desktop application, use the PDF export feature to generate a report containing:

- Prediction result.
- Pneumonia probability.
- Original image.
- Processed image.
- CAM heatmap.
- Model and calibration details.
- Important disclaimer.

---

## 📁 Project Structure

```text
X-Ray-Triage/
│
├── app/
│   ├── examples/
│   │   ├── examples.json
│   │   └── test_*.png
│   │
│   └── limits.md
│
├── artifacts/
│   ├── triage.onnx
│   ├── calibration.json
│   └── metrics.json
│
├── docs/
│   ├── examples.png
│   ├── reliability.png
│   └── coverage.png
│
├── src/
│   └── triage/
│       ├── __init__.py
│       ├── calibration.py
│       ├── predictor.py
│       ├── preprocess.py
│       └── stub.py
│
├── scripts/
│   ├── evaluate.py
│   ├── evaluate_baseline.py
│   └── make_figures.py
│
├── tests/
│   ├── test_app.py
│   ├── test_calibration.py
│   ├── test_desktop_gui.py
│   ├── test_evaluate.py
│   └── test_preprocess_predictor.py
│
├── train/
│   ├── baseline_only.py
│   ├── resnet.py
│   └── run.py
│
├── desktop_gui.py
├── streamlit_app.py
├── requirements.txt
├── requirements-desktop.txt
└── README.md
```

---

## 🧠 Machine Learning Methodology

### Dataset

This project uses **PneumoniaMNIST**, provided by the MedMNIST collection.

Dataset characteristics:

- Based on 5,856 pediatric chest X-ray images.
- Two categories: Normal and Pneumonia.
- Standardized image resolution of 128 × 128 pixels.
- Separate training, validation and test splits.

### Training Approach

Two model approaches were evaluated:

**1. Frozen ResNet-18 + Logistic Regression**

- Uses ImageNet pretrained ResNet-18 features.
- Extracts pooled image features.
- Trains an L2-regularized logistic regression classifier.

**2. Fine-Tuned ResNet-18**

- Fine-tunes the pretrained network.
- Uses AdamW optimization.
- Applies image augmentation.
- Selects the best checkpoint using validation Negative Log-Likelihood.

The selected fine-tuned model is exported to ONNX for deployment.

### Probability Calibration

Temperature Scaling is applied to the model's raw logits:

\[
P(\text{pneumonia}) =
\sigma\left(\frac{z}{T}\right)
\]

Where:

- \(z\) is the model logit.
- \(T\) is the fitted temperature.
- \(\sigma\) is the sigmoid function.

The fitted temperature is stored in `artifacts/calibration.json`.

---

## 🔬 Evaluation and Testing

The project includes automated tests for important application components.

Run tests using:

```bash
pip install -r requirements-dev.txt
pytest
```

The evaluation scripts are available in the `scripts/` directory.

```bash
python scripts/evaluate.py
```

The training pipeline is available through:

```bash
python train/run.py --help
```

Training requires the appropriate dataset and pretrained weights.

---

## 🔐 Privacy

Uploaded X-ray images are processed in memory for inference.

The application does not intentionally store or log uploaded images.

However, users should avoid uploading personally identifiable medical images to public or shared environments.

---

## ⚠️ Limitations and Medical Disclaimer

This application is strictly an educational and research prototype.

**It is NOT a medical device and is NOT approved for clinical diagnosis.**

Important limitations:

1. The model is trained on a single public pediatric chest X-ray dataset.
2. It has not been validated on adult chest X-rays.
3. It has not been clinically validated across hospitals or imaging devices.
4. It only distinguishes dataset-defined Normal and Pneumonia categories.
5. It is not designed to identify other diseases or radiological abnormalities.
6. Input preprocessing reduces images to 128 × 128 pixels, potentially removing important details.
7. The probability calibration may not generalize to other patient populations.
8. CAM heatmaps are approximate model-activation visualizations, not medical explanations.
9. The model may produce incorrect or confidently incorrect predictions.

**Never use this software to diagnose pneumonia, rule out pneumonia, determine treatment, or replace a qualified radiologist or healthcare professional.**

For additional details, see [`app/limits.md`](app/limits.md).

---

## 📚 Dataset and Acknowledgements

### Dataset

PneumoniaMNIST from MedMNIST v3.0.

Citation:

Yang et al., MedMNIST v3: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification, *Scientific Data*, 2023.

- Dataset DOI: [10.5281/zenodo.10519652](https://doi.org/10.5281/zenodo.10519652)
- MedMNIST: https://medmnist.com/
- Dataset License: CC BY 4.0.

### Technologies and Libraries

- Python
- PyTorch
- Torchvision
- ResNet-18
- ONNX
- ONNX Runtime
- NumPy
- Pillow
- Streamlit
- Tkinter
- ReportLab
- PyInstaller

---

## 📦 Releases

Prebuilt Windows desktop versions will be published under GitHub Releases.

**[⬇️ Download Latest Windows Release](../../releases/latest)**

Release assets may include:

- Windows desktop executable (`.exe`).
- Required model files, if not bundled.
- Calibration configuration, if not bundled.
- Release-specific installation instructions.

Check the release notes for compatibility, changes and known issues.

---

## 🛣️ Future Improvements

Potential future development directions:

- External dataset validation.
- Evaluation across different patient populations.
- Improved probability calibration.
- More robust uncertainty estimation.
- Additional chest X-ray classification categories.
- Enhanced explainability techniques.
- Expanded model benchmarking.
- Improved desktop deployment and packaging.

---

## 👨‍💻 Author

**Rohit Ekka**

Developer of X-Ray Triage, Calibrated.

---

## ⭐ Support the Project

If you find this project interesting or useful for learning about medical imaging AI, deep learning, model calibration or selective prediction:

- ⭐ Star this repository.
- 🍴 Fork the project.
- 🐛 Report bugs and issues.
- 💡 Suggest improvements.
- 🤝 Contribute to development.

Your feedback and contributions are welcome!

---

<p align="center">
  <strong>Built with Python, Deep Learning and a Focus on Responsible AI.</strong>
</p>

<p align="center">
  <sub>For educational and research purposes only. Not for clinical use.</sub>
</p>
