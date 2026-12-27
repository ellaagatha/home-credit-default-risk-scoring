from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import json
import os
import numpy as np

# Initialize FastAPI app
app = FastAPI(
    title="Home Credit Default Risk Scoring API",
    description="REST API to predict loan default probability and underwriting decisions (Approve/Reject).",
    version="1.0.0"
)

# Artifact paths matching notebooks/home_credit_artifacts/
ARTIFACTS_DIR = os.path.join("notebooks", "home_credit_artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "lightgbm_model.joblib")
CALIBRATOR_PATH = os.path.join(ARTIFACTS_DIR, "calibrator_lightgbm.joblib")
PREPROCESSOR_PATH = os.path.join(ARTIFACTS_DIR, "preprocessor_lightgbm.joblib")
METADATA_PATH = os.path.join(ARTIFACTS_DIR, "metadata.json")

# Default optimal threshold (overridden automatically if found in metadata.json)
OPTIMAL_THRESHOLD = 0.15

# Global variables for artifacts
model = None
calibrator = None
preprocessor = None

@app.on_event("startup")
def load_artifacts():
    global model, calibrator, preprocessor, OPTIMAL_THRESHOLD

    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    if os.path.exists(CALIBRATOR_PATH):
        calibrator = joblib.load(CALIBRATOR_PATH)
    if os.path.exists(PREPROCESSOR_PATH):
        preprocessor = joblib.load(PREPROCESSOR_PATH)

    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, "r") as f:
                meta = json.load(f)
                if "optimal_threshold" in meta:
                    OPTIMAL_THRESHOLD = float(meta["optimal_threshold"])
                elif "threshold" in meta:
                    OPTIMAL_THRESHOLD = float(meta["threshold"])
        except Exception:
            pass

# Input schema for loan applications
class LoanApplication(BaseModel):
    EXT_SOURCE_MEAN: float = Field(..., example=0.52, description="Mean external credit bureau score")
    EXT_SOURCE_STD: float = Field(..., example=0.12, description="Standard deviation of external scores")
    AMT_INCOME_TOTAL: float = Field(..., example=180000.0, description="Total annual income")
    AMT_CREDIT: float = Field(..., example=450000.0, description="Loan credit amount requested")
    AMT_ANNUITY: float = Field(..., example=25000.0, description="Loan annuity per period")
    DAYS_BIRTH: int = Field(..., example=-12000, description="Age in days (negative)")
    DAYS_EMPLOYED: int = Field(..., example=-1500, description="Days employed (negative)")

# Endpoint 1: Health Check
@app.get("/")
def home():
    return {
        "status": "online",
        "service": "Home Credit Default Risk API",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "calibrator_loaded": calibrator is not None,
        "threshold": OPTIMAL_THRESHOLD,
        "docs": "/docs"
    }

# Endpoint 2: Credit Risk Prediction
@app.post("/predict")
def predict_default_risk(application: LoanApplication):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Ensure lightgbm_model.joblib exists in notebooks/home_credit_artifacts/."
        )

    try:
        # Convert JSON input to a 1-row DataFrame
        input_df = pd.DataFrame([application.dict()])
        
        if preprocessor is not None and hasattr(preprocessor, "feature_names_in_"):
         expected_cols = list(preprocessor.feature_names_in_)
         input_df = pd.DataFrame([{col: np.nan for col in expected_cols}])
         for col, val in input_df.items():
             if col in input_df.columns:
                 input_df.at[0, col] = val
         X_processed = preprocessor.transform(input_df)

        else:
            input_df = pd.DataFrame([input_df])
            X_processed = preprocessor.transform(input_df) if preprocessor is not None else input_df

        # Apply preprocessor if available
        if preprocessor is not None:
            X_processed = preprocessor.transform(input_df)
        else:
            X_processed = input_df

        # Calculate default probability
        if calibrator is not None:
            prob_default = float(calibrator.predict_proba(X_processed)[0][1])
        else:
            prob_default = float(model.predict_proba(X_processed)[0][1])

        # Decision based on cost-sensitive threshold (5*FN + 1*FP)
        decision = "REJECT" if prob_default >= OPTIMAL_THRESHOLD else "APPROVE"
        risk_level = (
            "HIGH" if prob_default >= 0.30 else
            "MEDIUM" if prob_default >= OPTIMAL_THRESHOLD else
            "LOW"
        )

        return {
            "default_probability": round(prob_default, 4),
            "threshold_used": round(OPTIMAL_THRESHOLD, 4),
            "decision": decision,
            "risk_level": risk_level
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}"
        )