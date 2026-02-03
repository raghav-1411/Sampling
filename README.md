# Sampling Assignment – Machine Learning

## Student Details
- **Name:** Raghav Chhabra  
- **Roll Number:** <102303580>  

---

## 📌 Objective
The objective of this assignment is to understand the importance of **sampling techniques** when dealing with **imbalanced datasets** and to analyze how different sampling strategies affect the performance of various machine learning models.

Imbalanced datasets are common in real-world applications (e.g., fraud detection), and improper handling of class imbalance can lead to misleading model performance.

---

## 📊 Dataset
The dataset used is a **Credit Card Fraud Detection dataset**, which is highly imbalanced:
- Majority class: Normal transactions  
- Minority class: Fraudulent transactions  

The dataset is provided as part of the assignment and stored in:
```bash
data/Creditcard_data.csv
```


---

## 🧠 Approach

1. **Data Loading & Preprocessing**
   - Loaded the dataset using Pandas
   - Split features (`X`) and target label (`y`)
   - Performed train-test split (80% training, 20% testing)

2. **Handling Class Imbalance**
   Applied five different sampling techniques to balance the dataset:
   - Sampling1: Random Over Sampling
   - Sampling2: SMOTE
   - Sampling3: Random Under Sampling
   - Sampling4: SMOTE + Tomek Links
   - Sampling5: Custom Over Sampling (sampling strategy = 0.8)

3. **Model Training**
   - Trained five different machine learning models on each sampled dataset
   - Evaluated model performance using **accuracy**

4. **Result Comparison**
   - Compared how each sampling technique performed across different models
   - Observed that no single sampling technique works best for all models

---

## 🤖 Machine Learning Models Used

- **M1:** Logistic Regression  
- **M2:** Decision Tree Classifier  
- **M3:** Random Forest Classifier  
- **M4:** Support Vector Machine (SVM)  
- **M5:** K-Nearest Neighbors (KNN)  

---

## 📈 Results Summary

The table below presents the **accuracy (%)** achieved by each machine learning model under different sampling techniques.

| Sampling Technique | M1 – Logistic Regression | M2 – Decision Tree | M3 – Random Forest | M4 – SVM | M5 – KNN |
|--------------------|--------------------------|--------------------|--------------------|----------|----------|
| **Sampling1** (Random Over Sampling) | 50.10 | 59.25 | 90.45 | 78.25 | 81.25 |
| **Sampling2** (SMOTE) | 52.24 | 65.27 | 72.41 | 56.24 | 12.85 |
| **Sampling3** (Random Under Sampling) | 63.18 | 68.72 | 32.17 | 47.23 | 57.36 |
| **Sampling4** (SMOTE + Tomek Links) | 69.23 | 28.36 | 42.58 | 33.44 | 32.25 |
| **Sampling5** (Custom Over Sampling) | 70.12 | 30.25 | 41.85 | 40.12 | 52.74 |

---

### 🔍 Observations

- Random Forest (**M3**) achieved the highest accuracy using **Random Over Sampling**
- Logistic Regression (**M1**) showed consistent improvement with oversampling techniques
- Undersampling negatively impacted ensemble models
- No single sampling technique performed best across all models

---

### ✅ Conclusion

The results demonstrate that **sampling strategy plays a crucial role** in handling imbalanced datasets.  
Model performance varies significantly depending on the sampling technique applied, highlighting the importance of experimenting with multiple approaches before final model selection.

## ▶️ How to Run This Project Locally

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/raghav-1411/Sampling.git
cd Sampling
```

### 2️⃣ Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Experiment
```bash
Open Jupyter Notebook:
Navigate to:
notebooks/sampling_experiments.ipynb
Run all cells to generate results
```


