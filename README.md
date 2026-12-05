# PricePulse – AI-Powered Dynamic Pricing Platform

PricePulse is an intelligent dynamic pricing platform that uses machine learning, demand forecasting, competitor price intelligence, and inventory analysis to recommend adaptive product prices.

## Features

- Demand forecasting using Random Forest and XGBoost
- Dynamic price recommendations
- Competitor price monitoring through a REST API (simulated data)
- Inventory-aware and demand-aware pricing adjustments
- Price elasticity analysis
- Flash sale detection
- Demand aggregation using sliding windows
- FastAPI backend for pricing services
- Streamlit dashboard for interactive analysis
- Model performance comparison and evaluation

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Streamlit
- FastAPI and Uvicorn
- Matplotlib and Seaborn

## Project Structure

\\\	ext
PricePulse/
+-- app.py
+-- api.py
+-- competitor_api.py
+-- train_model.py
+-- analyze_price_elasticity.py
+-- validate_price_elasticity.py
+-- generate_data.py
+-- requirements.txt
+-- data/
+-- models/
+-- reports/
+-- src/
+-- cep_java/
\\\

## Installation

Clone the repository:

\\\ash
git clone YOUR_GITHUB_REPOSITORY_URL
cd PricePulse
\\\

Create and activate a virtual environment:

\\\ash
python -m venv venv
\\\

Windows PowerShell:

\\\powershell
.\venv\Scripts\Activate.ps1
\\\

Install dependencies:

\\\ash
pip install -r requirements.txt
\\\

## Run the Dashboard

\\\ash
streamlit run app.py
\\\

## Run the Pricing API

\\\ash
python -m uvicorn api:app --reload --port 8000
\\\

API documentation:

http://127.0.0.1:8000/docs

## Model Evaluation

The saved experiment compares Random Forest and XGBoost using a chronological train-test split.

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| MAE | 4.561 | 4.703 |
| RMSE | 25.613 | 26.009 |
| R² | 0.152 | 0.125 |

Random Forest was selected based on its lower test MAE. XGBoost achieved the required MAE target of below 8 in the recorded experiment.

## Implementation Notes and Limitations

- Competitor prices currently use simulated external REST API data.
- Demand sliding-window processing has been demonstrated using sample data; full-scale streaming deployment is not claimed.
- Full Apache Flink CEP integration and TensorFlow baseline prediction are not implemented.
- Flash-sale detection includes historical analysis and a Java CEP prototype.
- Model evaluation results are based on the available historical Online Retail dataset.
- Revenue uplift and stockout reduction have not been established through production experiments.

## Dataset

The project uses historical Online Retail transaction data for demand analysis and forecasting.

## Disclaimer

Price recommendations are experimental outputs based on historical data and simulated competitor information. They are not guaranteed business outcomes.

---
Developed as an AI/ML internship portfolio project.
