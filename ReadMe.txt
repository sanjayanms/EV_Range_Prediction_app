# ⚡ Electric Vehicle Range Prediction

## 📌 Overview

This project builds a machine learning model to predict the driving range of electric vehicles (EVs) using real-world vehicle specifications.

It demonstrates a complete ML workflow — from data ingestion and preprocessing to model building and evaluation — wrapped into a reproducible pipeline and deployable application.

---

## 📊 Dataset

* Source: Kaggle EV specifications dataset (2025)
* Includes features such as:

  * Battery capacity & structure
  * Drivetrain
  * Vehicle segment & body type
  * Cargo volume
  * Charging capabilities

---

## 🔍 Exploratory Data Analysis

Initial analysis revealed:

* Some features had **low variance** (e.g., battery type, fast charge port)
* Certain columns were **irrelevant or redundant** (e.g., model name, URLs)
* Missing values required handling
* Mixed data types required cleaning (e.g., cargo volume)

---

## 🧹 Data Preprocessing

Key preprocessing steps:

* Dropped non-informative features:

  * `battery_type`, `fast_charge_port`, `model`, `brand`, etc.
* Converted inconsistent data types
* Handled missing values using imputation
* Separated:

  * Numerical features
  * Categorical features

---

## ⚙️ Machine Learning Pipeline

A full **Scikit-learn Pipeline** was implemented for robustness and reproducibility.

### Pipeline Components:

* **Numerical features:**

  * Imputation (SimpleImputer)
  * Scaling (StandardScaler)

* **Categorical features:**

  * Encoding (OneHotEncoder)

* **Model:**

  * Random Forest Regressor

* *(Optional)* Feature selection via `SelectFromModel`

---

## 🧠 Model Details

* **Problem Type:** Regression
* **Target Variable:** `range_km`
* **Algorithm:** Random Forest Regressor

The model captures nonlinear relationships between EV specifications and driving range.

---

## 📈 Evaluation

* Model evaluated using train-test split
* Performance measured using pipeline `.score()` (R²)

> The pipeline ensures that preprocessing and prediction are fully integrated, reducing data leakage and improving reliability.

---

## 🐳 Deployment

The model is deployed as an application using Docker, enabling:

* Easy environment setup
* Reproducible results
* Scalable deployment

---

## 📂 Project Structure

```bash
├── notebook/                # Data analysis & model development
├── app/                     # Application code
├── data/                    # Dataset
├── Dockerfile              # Container setup
├── requirements.txt        # Dependencies
└── README.md
```

---

## 🚀 How to Run

### Using Docker

```bash
docker build -t ev-range-app .
docker run -p 5000:5000 ev-range-app
```

Then open:

```
http://localhost:5000
```

---

## 💡 Key Learnings

* Importance of **feature selection** in real-world datasets
* Building **robust ML pipelines**
* Handling mixed data types effectively
* Deploying ML models using Docker

---

## 🔮 Future Improvements

* Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
* Try advanced models (XGBoost, LightGBM)
* Add real-time inputs (weather, terrain)
* Deploy to cloud (AWS/GCP)

---

## 🤝 Contributing

Feel free to fork the repo and contribute!

---

## 📬 Contact

Let’s connect and discuss ML, EVs, or deployment!

---

⭐ If you found this project helpful, please give it a star!
