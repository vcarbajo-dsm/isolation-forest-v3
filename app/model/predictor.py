import os
import json
import logging
import threading
import onnxruntime as rt
import numpy as np
from typing import Dict, Any, Tuple
from app.config import settings
from app.utils.helpers import preprocess_new_session

logger = logging.getLogger(__name__)

class Predictor:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = super(Predictor, cls).__new__(cls, *args, **kwargs)
                    cls._instance._initialized = False
        return cls._instance

    def initialize(self):
        if self._initialized:
            return
        
        logger.info("Initializing Predictor Singleton (Lazy Loading Mode)...")
        self.sessions: Dict[str, rt.InferenceSession] = {}
        self.metadata: Dict[str, Any] = {}
        
        # Load metadata
        if not os.path.exists(settings.METADATA_PATH):
            raise FileNotFoundError(f"Metadata file not found at {settings.METADATA_PATH}")
            
        with open(settings.METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
            
        self.model_features = self.metadata.get("MODEL_FEATURES", [])
        self.perf_features = self.metadata.get("PERF_FEATURES", [])
        self.athlete_meta = self.metadata.get("athletes", {})
        
        # Initialize thread locks for session dictionary and lazy loading
        self.session_lock = threading.Lock()
        
        self._initialized = True
        logger.info("Predictor initialized successfully. Models will be loaded on demand.")

    def _load_single_model(self, athlete_id: str) -> rt.InferenceSession:
        onnx_path = os.path.join(settings.MODELS_DIR, f"{athlete_id}.onnx")
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model file for athlete {athlete_id} not found at {onnx_path}")
            
        try:
            opts = rt.SessionOptions()
            opts.log_severity_level = 3  # Logs warnings and errors only
            
            session = rt.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            
            with self.session_lock:
                self.sessions[athlete_id] = session
                
            logger.info(f"Loaded ONNX model for athlete {athlete_id}")
            return session
        except Exception as e:
            logger.error(f"Error initializing ONNX InferenceSession for athlete {athlete_id}: {e}")
            raise e

    def get_model_info(self) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
            
        with self.session_lock:
            loaded_ids = list(self.sessions.keys())
            
        return {
            "total_models_loaded": len(loaded_ids),
            "model_features": self.model_features,
            "perf_features": self.perf_features,
            "available_athlete_ids": list(self.athlete_meta.keys()),
            "loaded_athlete_ids": loaded_ids,
            "contamination_rates": {
                aid: meta.get("contamination_usado") 
                for aid, meta in self.athlete_meta.items()
            }
        }

    def predict(
        self, 
        athlete_id: int, 
        start_date: str, 
        raw_features: Dict[str, float]
    ) -> Tuple[bool, float, str, str]:
        if not self._initialized:
            self.initialize()
            
        ath_key = str(athlete_id)
        if ath_key not in self.athlete_meta:
            raise ValueError(f"Athlete ID {athlete_id} not found in historical metadata database.")
            
        # Get or lazy load the ONNX session
        with self.session_lock:
            session = self.sessions.get(ath_key)
            
        if session is None:
            logger.info(f"Model for athlete {athlete_id} not loaded yet. Loading on-demand...")
            session = self._load_single_model(ath_key)
            
        meta = self.athlete_meta[ath_key]
        history = meta.get("history", [])
        train_median = meta.get("train_median", {})
        
        # 1. Preprocess new session features (creates the 23-feature vector)
        features_vec = preprocess_new_session(
            history=history,
            new_session={"Start Date": start_date, **raw_features},
            model_features=self.model_features,
            perf_features=self.perf_features
        )
        
        # 2. Run ONNX inference
        input_name = session.get_inputs()[0].name
        
        # ONNX model outputs:
        # Output 0: label (shape: [None, 1], values: -1 or 1)
        # Output 1: scores (shape: [None, 1], float)
        outputs = session.run(None, {input_name: features_vec})
        
        # Extract predictions
        label = int(outputs[0][0][0])  # -1 for anomaly, 1 for normal
        score = float(outputs[1][0][0])
        
        is_anomaly = (label == -1)
        
        # 3. Calculate direction of typical session
        if not is_anomaly:
            atypical_direction = "Normal"
            anomaly_label = "✅ Sessão Normal"
        else:
            # Compara distância média da sessão vs mediana histórica do treino
            deltas = []
            for feat in self.perf_features:
                val = raw_features[feat]
                median_val = train_median.get(feat, 0.0)
                deltas.append(val - median_val)
            mean_delta = np.mean(deltas)
            
            atypical_direction = "Acima do padrão" if mean_delta > 0 else "Abaixo do padrão"
            arrow = "📈" if atypical_direction == "Acima do padrão" else "📉"
            anomaly_label = f"⚠️ Sessão Atípica — {arrow} {atypical_direction}"
            
        return is_anomaly, score, atypical_direction, anomaly_label

# Predictor instance for singleton import
predictor = Predictor()
