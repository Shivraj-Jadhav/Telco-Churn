import os
import pandas as pd
import mlflow

from src.utils.logger import get_logger
logger = get_logger(__name__)
logger.info("Inference started")

MODEL_DIR = "src/serving/model"

try:
    model = mlflow.pyfunc.load_model(MODEL_DIR)
    logger.info(f"Model loaded successfully from {MODEL_DIR}")

except Exception as e:
    logger.info(f"Failed to load model from {MODEL_DIR}: {e}")

    try:
        import glob
        local_model_paths = glob.glob("./mlruns/*/*/artifacts/model")
        if local_model_paths:
            latest_model = max(local_model_paths, key=os.path.getmtime)
            model = mlflow.pyfunc.load_model(latest_model)
            MODEL_DIR = latest_model
            logger.info(f"Fallback: loaded model from {latest_model}")
        else:
            raise Exception("No model found in local mlruns")

    except Exception as fallback_error:
        raise Exception(f"Failed to load model: {e}. Fallback Failed: {fallback_error}")



try:
    feature_file = os.path.join(MODEL_DIR, "feature_column.txt")
    with open(feature_file) as f:
        FEATURE_COLS = [ln.strip() for ln in f if ln.strip()]

    logger.info(f"Loaded {len(FEATURE_COLS)} feature columns from training")

except Exception as e:
    raise Exception(f"Failed to load feature columns: {e}")


BINARY_MAP = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
}

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

def _serve_transform(df: pd.DataFrame) -> pd.DataFrame:
    """ 
    Apply identical feature transformations as used during model training.
    
    This function is CRITICAL for production ML - it ensures that features are
    transformed exactly as they were during training to prevent train/serve skew.
    
    Transformation Pipeline:
    1. Clean column names and handle data types
    2. Apply deterministic binary encoding (using BINARY_MAP)
    3. One-hot encode remaining categorical features  
    4. Convert boolean columns to integers
    5. Align features with training schema and order
    
    Args:
        df: Single-row DataFrame with raw customer data
        
    Returns:
        DataFrame with features transformed and ordered for model input
        
    IMPORTANT: Any changes to this function must be reflected in training
    feature engineering to maintain consistency.
    """

    df = df.copy()

    df.columns = df.columns.str.strip()

    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

            df[c] = df[c].fillna(0)


    for c, mapping in BINARY_MAP.items():
        if c in df.columns:
            df[c]=(
                df[c]
                .astype(str)
                .str.strip()
                .map(mapping)
                .astype("Int64")
                .fillna(0)
                .astype(int) 
            )

    obj_cols = [c for c in df.select_dtypes(include=["object"]).columns]

    if obj_cols:
        df = pd.get_dummies(df, columns=obj_cols, drop_first=False)

    bool_cols = df.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        df[bool_cols] = df[bool_cols].astype(int)

    df = df.reindex(columns=FEATURE_COLS, fill_value=0)

    return df

def predict(input_dict: dict) -> str:
    """
    Main prediction function for customer churn inference.
    
    This function provides the complete inference pipeline from raw customer data
    to business-friendly prediction output. It's called by both the FastAPI endpoint
    and the Gradio interface to ensure consistent predictions.
    
    Pipeline:
    1. Convert input dictionary to DataFrame
    2. Apply feature transformations (identical to training)
    3. Generate model prediction using loaded XGBoost model
    4. Convert prediction to user-friendly string
    
    Args:
        input_dict: Dictionary containing raw customer data with keys matching
                   the CustomerData schema (18 features total)
                   
    Returns:
        Human-readable prediction string:
        - "Likely to churn" for high-risk customers (model prediction = 1)
        - "Not likely to churn" for low-risk customers (model prediction = 0)
        
    Example:
        >>> customer_data = {
        ...     "gender": "Female", "tenure": 1, "Contract": "Month-to-month",
        ...     "MonthlyCharges": 85.0, ... # other features
        ... }
        >>> predict(customer_data)
        "Likely to churn"
    """

    df = pd.DataFrame([input_dict])

    df_enc = _serve_transform(df)

    try:
        preds = model.predict(df_enc)

        if hasattr(preds, "tolist"):
            preds = preds.tolist()

        if isinstance(preds, (list, tuple)) and len(preds) == 1:
            result = preds[0]

        else: result = preds
    except Exception as e:
        raise Exception(f"Model prediction failed {e}")


    if result == 1:
        return "Likely to churn"

    else:
        return "Not likely to churn"