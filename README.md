# Predictive Maintenance MLOps

An end-to-end machine learning project for predicting industrial equipment failures and monitoring the model/data after deployment.

The project covers the complete ML workflow — model training, experiment tracking, batch/single prediction, data drift monitoring, and automated retraining when significant drift is detected.

## Problem Statement

Unexpected machine failures can lead to production downtime, maintenance costs, and operational losses.

The goal of this project is to build a predictive maintenance system that uses machine operating conditions to predict whether equipment is likely to fail.

The system also considers what happens **after the model is trained**:

* Is incoming data still similar to the training data?
* Has the data distribution changed?
* When should the model be retrained?
* Can experiments and monitoring results be tracked?

## Project Workflow

```text
Training Data
     │
     ▼
Data Preparation
     │
     ▼
Multiple ML Models
     │
     ├── Logistic Regression
     ├── Decision Tree
     ├── Random Forest
     ├── Gradient Boosting
     ├── XGBoost
     ├── CatBoost
     └── SVM
     │
     ▼
Model Evaluation
     │
     ▼
MLflow Experiment Tracking
     │
     ▼
Best Model Artifacts
     │
     ▼
Prediction Application
     │
     ▼
Live / Simulated Data
     │
     ▼
Data Drift Monitoring
     │
     ├── Evidently
     └── Jensen-Shannon Distance
     │
     ▼
Significant Drift?
     │
   ┌─┴─┐
  No  Yes
   │    │
   │    ▼
   │  Combine Data
   │    │
   │    ▼
   │  Retrain Models
   │    │
   └────┘
```

## Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset.

The main machine-related features include:

* Air temperature
* Process temperature
* Rotational speed
* Torque
* Tool wear
* Machine type
* Failure indicators

Target variable:

`Machine failure`

## Machine Learning

Seven classification models are trained and compared:

| Model               | Purpose                                   |
| ------------------- | ----------------------------------------- |
| Logistic Regression | Linear baseline                           |
| Decision Tree       | Rule-based model                          |
| Random Forest       | Ensemble of decision trees                |
| Gradient Boosting   | Sequential boosting                       |
| XGBoost             | Gradient boosting implementation          |
| CatBoost            | Boosting with categorical feature support |
| SVM                 | Margin-based classifier                   |

The training pipeline includes:

* Train/test split
* Numerical preprocessing
* Standard scaling
* One-hot encoding
* Model training
* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Precision-Recall AUC

Models and experiment results are tracked using MLflow.

## Model Artifacts

The training pipeline generates model files such as:

```text
best_model_RandomForest.pkl
best_model_XGBoost.pkl
best_model_CatBoost.pkl
best_model_GradientBoosting.pkl
best_model_DecisionTree.pkl
best_model_LogisticRegression.pkl
best_model_SVM.pkl
```

The prediction applications automatically locate the available `best_model_*.pkl` model artifacts.

## Prediction Application

The project contains a Streamlit application for interactive predictions.

The application supports:

### Single Prediction

Users can enter machine parameters such as:

* Temperature
* Process temperature
* Rotational speed
* Torque
* Tool wear
* Machine type

The application predicts whether the machine is at risk of failure.

### Batch Prediction

A CSV file can be uploaded to generate predictions for multiple records.

## Data Drift Monitoring

A machine learning model can become less reliable when the data it receives changes over time.

This project monitors incoming data against the original training data.

Two approaches are used:

### Evidently

Evidently is used to generate feature-level drift reports and identify changes between reference and current data.

### Jensen-Shannon Distance

Jensen-Shannon distance is also calculated for numerical features.

A configurable threshold is used to identify significant distribution changes.

The monitoring process generates:

```text
data_drift_results.json
```

and feature-level drift visualizations inside:

```text
drift_graphs/
```

## Automated Retraining

When significant drift is detected, the monitoring pipeline can trigger:

```text
combining.py
      ↓
train_pipeline.py
```

The process combines the original and incoming data, retrains the candidate models, and logs the retraining event in MLflow.

This creates a simple feedback loop:

```text
New Data
   ↓
Drift Detection
   ↓
Significant Drift
   ↓
Data Combination
   ↓
Model Retraining
   ↓
New Model Artifacts
```

## MLflow

MLflow is used for experiment tracking.

The project records model metrics including:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* PR-AUC

It also stores model artifacts and drift-monitoring results.

MLflow helps make the training and monitoring process reproducible and easier to compare.

## Project Structure

```text
predictive-maintenance-mlops/
│
├── app.py
├── app1.py
│
├── train_pipeline.py
├── monitor_drift.py
├── combining.py
│
├── generate_live_data.py
├── generate_synthetic_data.py
├── validate_synthetic_data.py
│
├── debug_failure_modes.py
├── predictive_maintenance_for_industrial_equipment.py
│
├── best_model_CatBoost.pkl
├── best_model_DecisionTree.pkl
├── best_model_GradientBoosting.pkl
├── best_model_LogisticRegression.pkl
├── best_model_RandomForest.pkl
├── best_model_SVM.pkl
├── best_model_XGBoost.pkl
│
├── ai4i2020.csv
├── data_drift_results.json
│
├── drift_graphs/
├── pr_curve_*.png
│
├── Dockerfile
├── Dockerfile.mlflow
├── dockerfile_fastapi
├── cloudbuild.yaml
│
├── requirements_2.txt
└── .gitignore
```

Generated experiment files such as MLflow runs, temporary datasets, and local Python cache files are intentionally excluded from Git tracking.

## Installation

Clone the repository:

```bash
git clone https://github.com/sanjibanidash/predictive-maintenance-mlops.git
cd predictive-maintenance-mlops
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements_2.txt
```

## Run the Prediction Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

## Run the Training Pipeline

The training pipeline can be executed with:

```bash
python train_pipeline.py
```

This trains the classification models and logs the experiments in MLflow.

## Run Data Drift Monitoring

Run:

```bash
python monitor_drift.py
```

The monitoring process compares reference and incoming data, creates drift reports, calculates drift scores, and can trigger retraining when the configured threshold is exceeded.

## Run MLflow

Start MLflow locally using:

```bash
mlflow ui
```

Then open the MLflow interface in your browser.

## Docker

The repository also contains Docker configuration files for containerizing the application and MLflow-related components.

## Key Learning Outcomes

This project helped me understand that building a machine learning model is only one part of the problem.

The larger workflow involves:

* Data preparation
* Feature preprocessing
* Model comparison
* Evaluation
* Experiment tracking
* Model artifacts
* Prediction serving
* Data drift
* Monitoring
* Retraining

The main focus of this project was therefore not just **"Can I train a model?"**, but **"What happens to the model after it has been trained?"**

## Future Improvements

Possible next steps include:

* Model performance monitoring in production
* A proper model registry and champion/challenger workflow
* CI/CD automation
* Cloud deployment
* Automated testing
* Better data validation
* API authentication
* Centralized monitoring dashboards
* Container orchestration

## Author

**Sanjibani Dash**

Data Science & AI Student

GitHub: https://github.com/sanjibanidash
