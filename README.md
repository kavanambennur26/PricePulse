# PricePulse – AI-Powered Dynamic Pricing Platform

**Live Demo:** [Open PricePulse Dashboard](https://pricepulse-ez3ecep3bshnjcncdmzjdn.streamlit.app/)

**GitHub Repository:** [kavanambennur26/PricePulse](https://github.com/kavanambennur26/PricePulse)

PricePulse is an intelligent dynamic pricing platform that uses machine learning, demand forecasting, competitor price intelligence, and inventory analysis to recommend adaptive product prices.

## Features

- Demand forecasting using Random Forest and XGBoost
- Dynamic price recommendations
- Competitor price monitoring through a simulated REST API
- Inventory-aware and demand-aware pricing adjustments
- Price elasticity analysis
- Flash sale detection
- Demand aggregation using sliding windows
- FastAPI backend
- Streamlit dashboard
- Model performance evaluation

## Technology Stack

- Python, Pandas, NumPy
- Scikit-learn, XGBoost
- Streamlit
- FastAPI, Uvicorn
- Matplotlib, Seaborn

## Project Structure

```text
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
```

## Installation

Clone the repository:

```bash
git clone https://github.com/kavanambennur26/PricePulse.git
cd PricePulse
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate in Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Dashboard

```bash
streamlit run app.py
```

## Run the Pricing API

```bash
python -m uvicorn api:app --reload --port 8000
```

API documentation: http://127.0.0.1:8000/docs

## Model Evaluation

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| MAE | 4.561 | 4.703 |
| RMSE | 25.613 | 26.009 |
| R² | 0.152 | 0.125 |

Random Forest was selected because it achieved the lower test MAE. XGBoost achieved the target MAE below 8.

## Implementation Notes and Limitations

- Competitor prices currently use simulated REST API data.
- Sliding-window processing was demonstrated using sample data.
- Full Apache Flink CEP integration is not implemented.
- TensorFlow baseline prediction is not implemented.
- Flash-sale detection includes historical analysis and a Java CEP prototype.
- Revenue uplift and stockout reduction have not been established through production experiments.

## Dataset

The project uses historical Online Retail transaction data. The preprocessed feature dataset is stored in compressed CSV format for efficient deployment.

## Disclaimer

Price recommendations are experimental outputs based on historical data and simulated competitor information. They are not guaranteed business outcomes.

---

Developed as an AI/ML internship portfolio project.
