import time
import logging
from fastapi import FastAPI, HTTPException, status
from app.config import settings
from app.schemas.predict import PredictRequest, PredictResponse
from app.model.predictor import predictor

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="REST API for Football Player Performance Anomaly Detection utilizing pre-trained Isolation Forest models compiled to ONNX.",
    version=settings.VERSION
)

@app.on_event("startup")
def startup_event():
    logger.info("Application starting up...")
    try:
        predictor.initialize()
        logger.info("ONNX models loaded into memory successfully.")
    except Exception as e:
        logger.critical(f"Failed to initialize predictor at startup: {e}")
        # We don't raise here so the app can still start and return errors on health check

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """
    Returns API status, checking if predictor is initialized and models are loaded.
    """
    is_ready = getattr(predictor, "_initialized", False)
    if is_ready:
        return {
            "status": "healthy",
            "predictor_ready": True,
            "models_loaded": len(predictor.sessions),
            "timestamp": time.time()
        }
    else:
        return {
            "status": "unhealthy",
            "predictor_ready": False,
            "models_loaded": 0,
            "timestamp": time.time()
        }

@app.get("/model-info", status_code=status.HTTP_200_OK)
def get_model_info():
    """
    Returns metadata about loaded models, features, available player IDs, and contamination rates.
    """
    try:
        info = predictor.get_model_info()
        return info
    except Exception as e:
        logger.error(f"Error fetching model info: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Predictor not initialized: {str(e)}"
        )

@app.post("/predict", response_model=PredictResponse, status_code=status.HTTP_200_OK)
def predict_anomaly(payload: PredictRequest):
    """
    Performs anomaly detection on the player performance features.
    Computes expanding z-scores & rolling features, applies player's specific RobustScaler, 
    and executes IsolationForest inference via ONNX Runtime.
    """
    start_time = time.perf_counter()
    logger.info(f"Received prediction request for Athlete ID: {payload.athlete_id}")
    
    try:
        is_anomaly, score, atypical_direction, anomaly_label = predictor.predict(
            athlete_id=payload.athlete_id,
            start_date=payload.start_date.isoformat(),
            raw_features=payload.features
        )
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        logger.info(
            f"Prediction completed for Athlete {payload.athlete_id} in {latency_ms:.2f}ms. "
            f"Result: {anomaly_label} (Score: {score:.4f})"
        )
        
        return PredictResponse(
            athlete_id=payload.athlete_id,
            is_anomaly=is_anomaly,
            anomaly_score=score,
            atypical_direction=atypical_direction,
            anomaly_label=anomaly_label
        )
        
    except ValueError as ve:
        logger.error(f"Validation error during prediction: {ve}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(ve)
        )
    except Exception as e:
        logger.error(f"Unexpected error during prediction: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred during inference: {str(e)}"
        )
