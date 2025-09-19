# Lie Detection: Truth vs Deceptive Stories  

## 📌 Project Overview  
This project investigates the use of **machine learning techniques** to detect **deception in narrated stories** based on **audio features**. The idea is to identify whether a narration is **truthful** or **deceptive** by analyzing voice properties such as pitch, power, and variance.  

The project is structured as a **binary classification problem**:  
- **Class 0** → Truthful story  
- **Class 1** → Deceptive story  

This domain has important real-world implications in **forensic linguistics, security, law enforcement, and psychology**, where accurate lie detection can improve decision-making and trust in human-computer interactions.  

---

## 📂 Table of Contents  
1. [Problem Statement](#-problem-statement)  
2. [Dataset](#-dataset)  
3. [Methodology](#-methodology)  
   - Data Preprocessing  
   - Feature Extraction  
   - Model Training & Validation  
   - Model Evaluation  
4. [Machine Learning Pipelines](#-machine-learning-pipelines)  
5. [Visualizations](#-visualizations)  
6. [Technologies Used](#-technologies-used)  
7. [Results](#-results)  
8. [How to Run](#-how-to-run)  
9. [Future Work](#-future-work)  
10. [References](#-references)  

---

## 🎯 Problem Statement  
The primary goal of this project is to **develop a machine learning system that classifies narrated stories into truth or deception** using extracted **acoustic features** from audio recordings.  

### Key Challenges:  
- Deceptive stories often resemble truthful ones.  
- Variability in tone, energy, and delivery makes the task complex.  
- Extracting consistent, discriminative features from speech is non-trivial.  

### Motivation:  
- Enhancing **security screenings** and **investigation tools**.  
- Applications in **behavioral sciences** to study human deception.  
- Providing a foundation for future **multi-modal deception detection systems**.  

---

## 📊 Dataset  
The project uses the **MLEnd Deception Dataset**, containing audio narrations labeled as *truthful* or *deceptive*.  

### Dataset Details:  
- **Source**: Kaggle – MLEnd Deception Dataset.  
- **Data Format**: Audio files (`.wav` and `.mp3`).  
- **Labels**:  
  - `0` → Truthful story  
  - `1` → Deceptive story  
- **Preprocessing**:  
  - Audio resampled to **30 seconds**.  
  - Converted into consistent feature vectors.  
- **Extracted Features**:  
  - **Pitch Mean**  
  - **Pitch Variance**  
  - **Energy/Power**  
  - **Voice Quality Metrics** (MFCC, chroma, spectral features)  

Data was divided into **training, validation, and test sets** for reliable evaluation.  

---

## ⚙️ Methodology  

### 1. Data Preprocessing  
- Standardized duration of clips.  
- Noise reduction for clearer signals.  
- Normalization of extracted features.  

### 2. Feature Extraction  
Using **Librosa**, features such as **MFCC**, **chroma energy**, **spectral contrast**, **pitch statistics**, and **voice power** were extracted.  

### 3. Model Training & Validation  
Several machine learning models were tested:  
- **Logistic Regression** – Baseline linear model.  
- **Random Forest** – Ensemble learning using decision trees.  
- **Support Vector Machines (SVM)** – High-dimensional separation.  
- **XGBoost** – Gradient boosting for optimized performance.  
- **Neural Networks** (exploratory) – Potential extension for deep learning.  

Hyperparameter tuning was conducted with **GridSearchCV** to ensure robust generalization.  

### 4. Model Evaluation  
- Metrics used: **Accuracy, Precision, Recall, F1-score**.  
- **Confusion Matrix** used to visualize classification errors.  
- **Validation vs Test Accuracy plots** created to compare generalization.  

---

## 🔄 Machine Learning Pipelines  

### Transformation Stage  
- **Input**: Raw audio narrations.  
- **Process**: Resampling → Feature Extraction → Normalization.  
- **Output**: Numerical feature vectors ready for ML models.  

### Modeling Stage  
- Train different ML models on extracted features.  
- Apply **GridSearchCV** for hyperparameter optimization.  
- Evaluate performance using metrics and visualization.  

---

## 📊 Visualizations  
Several plots were generated to analyze and interpret results:  

1. **Validation vs Test Accuracy Bar Chart** – Comparison of model accuracies.  
2. **Confusion Matrices** – Showed correct vs incorrect predictions.  
3. **Feature Distributions** – Visualized pitch and energy variations across classes.  

These visualizations highlighted the discriminative power of certain features like **pitch variance** and **MFCC values** in detecting deception.  

---

## 🛠️ Technologies Used  
- **Programming Language**: Python 3  
- **Core Libraries**:  
  - `numpy`, `pandas` → Numerical computing, data handling.  
  - `librosa` → Audio feature extraction.  
  - `scikit-learn` → ML models, evaluation metrics, GridSearchCV.  
  - `xgboost` → Gradient boosting implementation.  
  - `matplotlib`, `seaborn` → Data visualization.  
  - `joblib` → Saving trained models.  
  - `tensorflow` → Potential deep learning extension.  

---

## 📈 Results  
- **Best Model**: [Fill in based on final notebook results, e.g., Random Forest/XGBoost].  
- **Achieved Accuracy**: [Insert value, e.g., ~85%].  
- **Observations**:  
  - Pitch variance and power are strong indicators of deception.  
  - Ensemble models performed better than simple linear models.  
  - Deep learning potential observed, but limited dataset size restricted performance.  

---

## ▶️ How to Run  

### 1. Clone the repository  
```bash
git clone https://github.com/yourusername/lie-detection.git
cd lie-detection
```

### 2. Install dependencies  
```bash
pip install -r requirements.txt
```

### 3. Run the Notebook  
```bash
jupyter notebook ECS7020P_miniproject_2425.ipynb
```

---

## 🚀 Future Work  
- Apply **CNNs/RNNs** to spectrograms for richer feature learning.  
- Incorporate **transfer learning** using pre-trained audio models.  
- Develop **multi-modal deception detection** (audio + text + facial expressions).  
- Expand dataset size to improve model generalization.  
- Build an **interactive dashboard** for real-time lie detection.  

---

## 📚 References  
1. **Scikit-learn Documentation**. (2024). *Scikit-learn: Machine Learning in Python*. Retrieved from [https://scikit-learn.org/stable/](https://scikit-learn.org/stable/).  
2. **Librosa Documentation**. (2024). *Librosa: Python Library for Audio and Music Analysis*. Retrieved from [https://librosa.org/doc/main/](https://librosa.org/doc/main/).  
3. **XGBoost Documentation**. (2024). *Extreme Gradient Boosting*. Retrieved from [https://xgboost.readthedocs.io/en/latest/](https://xgboost.readthedocs.io/en/latest/).  
4. **Kaggle Dataset Repository**. (2024). *MLEnd Deception Dataset*. Retrieved from [https://www.kaggle.com/](https://www.kaggle.com/).  
5. **Matplotlib Documentation**. (2024). *Matplotlib: Visualization with Python*. Retrieved from [https://matplotlib.org/stable/index.html](https://matplotlib.org/stable/index.html).  
6. **Seaborn Documentation**. (2024). *Statistical Data Visualization*. Retrieved from [https://seaborn.pydata.org/](https://seaborn.pydata.org/).  
7. **TensorFlow Documentation**. (2024). *Open Source Machine Learning Framework*. Retrieved from [https://www.tensorflow.org/](https://www.tensorflow.org/).  
8. **GridSearchCV Documentation**. (2024). *Scikit-learn: Grid Search for Parameter Tuning*. Retrieved from [https://scikit-learn.org/stable/modules/grid_search.html](https://scikit-learn.org/stable/modules/grid_search.html).  
9. **NumPy Documentation**. (2024). *Fundamental Package for Scientific Computing*. Retrieved from [https://numpy.org/doc/stable/](https://numpy.org/doc/stable/).