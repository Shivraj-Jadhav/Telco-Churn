# Telco Customer Churn Prediction

An end-to-end machine learning pipeline and serving application for predicting customer churn in the telecommunications domain. The project covers automated data validation, feature engineering, class-imbalanced XGBoost training, MLflow experiment tracking, and real-time inference through a FastAPI backend and Gradio web interface.

## Overview & Pipeline Workflow

The training pipeline (`scripts/run_pipeline.py`) executes seven sequential stages:

1. **Data Loading:** Reads the raw Telco Customer Churn CSV dataset with schema and path checks (`src/data/load_data.py`).
2. **Data Quality Validation:** Validates required columns, null constraints, unique `customerID` values, categorical sets, and numeric bounds using Great Expectations (`src/utils/validate_data.py`).
3. **Data Preprocessing:** Cleans data types, handles missing values, and exports a processed dataset (`src/data/preprocess.py`).
4. **Feature Engineering:** Applies binary and one-hot encoding and converts boolean features to integer representations for XGBoost (`src/features/build_features.py`).
5. **Model Training:** Handles class imbalance via `scale_pos_weight` and trains a tuned `XGBClassifier` (`n_estimators=301`, `learning_rate=0.034`, `max_depth=7`).
6. **Evaluation:** Applies a classification threshold (`default: 0.35`) optimized for churn recall and logs Precision, Recall, F1 Score, ROC AUC, and latency metrics.
7. **Experiment & Artifact Tracking:** Logs hyperparameters, metrics, the serialized XGBoost model, `preprocessing.pkl`, and `feature_column.txt` to MLflow (`mlruns/`).

## Project Structure

```text
Telco-Churn/
├── notebooks/
│   └── EDA.ipynb                                  # Exploratory data analysis
├── scripts/
│   ├── prepare_processed_data.py                  # Standalone data preparation script
│   ├── run_pipeline.py                            # End-to-end training & MLflow logging pipeline
│   ├── test_fastapi.py                            # API endpoint verification script
│   ├── test_pipeline_phase1_data_features.py      # Data & feature engineering tests
│   └── test_pipeline_phase2_modeling.py           # Model training & evaluation tests
├── src/
│   ├── app/
│   │   ├── app.py                                 # Gradio UI definition
│   │   └── main.py                                # FastAPI application & Gradio mount (/ui)
│   ├── data/
│   │   ├── load_data.py                           # Raw CSV loader
│   │   └── preprocess.py                          # Data cleaning & type casting
│   ├── features/
│   │   └── build_features.py                      # Feature encoding & transformations
│   ├── models/
│   │   ├── evaluate.py                            # Model evaluation utilities
│   │   ├── train.py                               # Model training utilities
│   │   └── tune.py                                # Hyperparameter tuning (Optuna)
│   ├── serving/
│   │   └── inference.py                           # Artifact loading & prediction logic
│   └── utils/
│       ├── logger.py                              # Application logging configuration
│       └── validate_data.py                       # Great Expectations validation rules
├── .gitignore
├── README.md
└── requirements.txt
```

## Tech Stack

- **Data & Validation:** Python 3.12, Pandas, NumPy, Great Expectations
- **Machine Learning & Tuning:** XGBoost, LightGBM, Scikit-learn, Optuna
- **Experiment Tracking:** MLflow
- **Serving & UI:** FastAPI, Uvicorn, Pydantic, Gradio

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Shivraj-Jadhav/Telco-Churn.git](https://github.com/Shivraj-Jadhav/Telco-Churn.git)
   cd Telco-Churn
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

4. **Add the dataset:**
   Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` inside `data/raw/`.

## Usage

### 1. Run the Training Pipeline

Because `mlruns/` and `artifacts/` are excluded from version control, run the training pipeline first to generate the model and feature metadata artifacts:

```powershell
# On Windows PowerShell, enable UTF-8 output for console logs
$env:PYTHONUTF8 = 1

python scripts/run_pipeline.py --input data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv --target Churn
```

**Optional CLI Arguments:**
- `--threshold` (default: `0.35`): Probability threshold for churn classification
- `--test_size` (default: `0.2`): Train/test split ratio
- `--experiment` (default: `"Telco Churn"`): MLflow experiment name
- `--mlflow_uri` (default: `None`): Custom MLflow tracking URI

> **Note:** Each training run creates a new `<run_id>` folder inside `mlruns/<experiment_id>/`. Ensure the artifact path in `src/serving/inference.py` points to your active run ID (and contains `feature_column.txt` inside `artifacts/model/`) before starting the server.

### 2. Start the API & Gradio Web UI

```bash
uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```

Once running, access the interfaces in your browser:
- **Gradio Web UI:** `http://127.0.0.1:8000/ui`
- **FastAPI Interactive Docs (Swagger):** `http://127.0.0.1:8000/docs`

### 3. Sample Prediction Request

```bash
curl -X POST "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5,
    "TotalCharges": 1074.0
  }'
```

## Running Tests

```bash
pytest scripts/test_pipeline_phase1_data_features.py scripts/test_pipeline_phase2_modeling.py scripts/test_fastapi.py
```
